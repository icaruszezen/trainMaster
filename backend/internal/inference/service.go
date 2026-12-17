// Package inference implements an ephemeral, in-memory interactive inference
// broker between the web workbench (/models/inference) and warm-resident
// InferenceWorkers running on connected training nodes.
//
// Uploaded images never touch PostgreSQL or long-term storage: image bytes are
// held in memory solely for the duration of an in-flight Predict call and
// released immediately once the worker responds or the client cancels.
package inference

import (
	"cmp"
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/icaruszezen/trainmaster/backend/internal/compute"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
)

// ModelStore is the subset of model.Service used by the inference broker.
type ModelStore interface {
	GetModel(ctx context.Context, id int64) (model.Model, error)
	OpenModelFile(ctx context.Context, id int64) (*model.File, error)
}

// ComputeStore is the subset of compute.Service used by the inference broker.
type ComputeStore interface {
	List(ctx context.Context) ([]compute.Node, error)
}

// Options configures a Service.
type Options struct {
	Models         ModelStore
	Compute        ComputeStore
	Logger         *slog.Logger
	Now            func() time.Time
	PredictTimeout time.Duration
	UnloadTimeout  time.Duration
	ActiveTTL      time.Duration
}

// Service brokers ephemeral interactive inference requests to trainer nodes.
type Service struct {
	models         ModelStore
	compute        ComputeStore
	log            *slog.Logger
	clock          func() time.Time
	predictTimeout time.Duration
	unloadTimeout  time.Duration
	activeTTL      time.Duration

	mu       sync.Mutex
	workers  map[int64]*workerState
	commands map[string]*pendingCommand

	closing chan struct{}
	closeMu sync.Once
}

type workerState struct {
	nodeID       int64
	lastSeen     time.Time
	capabilities AgentCapabilities
	busy         bool
	warmState    *AgentWarmState
	queue        []*pendingCommand
	notify       chan struct{}
	pollCancel   chan struct{}
}

type pendingCommand struct {
	id          string
	kind        string
	targetNode  int64
	claimedBy   int64
	cmd         *AgentCommand
	imageBytes  []byte
	contentType string
	done        chan commandOutcome
	finished    bool
}

type commandOutcome struct {
	ok     bool
	errMsg string
	detail string
	result *AgentPredictResult
}

var cudaDeviceRe = regexp.MustCompile(`^cuda:(\d+)$`)

// NewService constructs a new interactive inference broker.
func NewService(o Options) *Service {
	log := o.Logger
	if log == nil {
		log = slog.Default()
	}
	clock := o.Now
	if clock == nil {
		clock = time.Now
	}
	predictTimeout := o.PredictTimeout
	if predictTimeout <= 0 {
		predictTimeout = PredictTimeout
	}
	unloadTimeout := o.UnloadTimeout
	if unloadTimeout <= 0 {
		unloadTimeout = UnloadTimeout
	}
	activeTTL := o.ActiveTTL
	if activeTTL <= 0 {
		activeTTL = WorkerActiveTTL
	}
	return &Service{
		models:         o.Models,
		compute:        o.Compute,
		log:            log,
		clock:          clock,
		predictTimeout: predictTimeout,
		unloadTimeout:  unloadTimeout,
		activeTTL:      activeTTL,
		workers:        make(map[int64]*workerState),
		commands:       make(map[string]*pendingCommand),
		closing:        make(chan struct{}),
	}
}

// StopLongPolls wakes all waiting agent polls so HTTP shutdown returns promptly.
func (s *Service) StopLongPolls() {
	s.closeMu.Do(func() { close(s.closing) })
}

func (s *Service) now() time.Time { return s.clock() }

func (s *Service) getOrCreateWorkerLocked(nodeID int64) *workerState {
	w, ok := s.workers[nodeID]
	if !ok {
		w = &workerState{
			nodeID: nodeID,
		}
		s.workers[nodeID] = w
	}
	return w
}

func (s *Service) hasInFlightCommandLocked(nodeID int64) bool {
	for _, pc := range s.commands {
		if pc.claimedBy == nodeID && !pc.finished {
			return true
		}
	}
	return false
}

func (s *Service) isWorkerActiveLocked(w *workerState, now time.Time) bool {
	if w == nil || w.lastSeen.IsZero() {
		return false
	}
	if !w.capabilities.Torch || !w.capabilities.Ultralytics {
		return false
	}
	elapsed := now.Sub(w.lastSeen)
	if elapsed <= s.activeTTL {
		return true
	}
	// While executing a slow cold-start or CPU inference, the sequential worker
	// loop cannot re-poll until the command completes; keep it marked active for
	// the duration of its in-flight command window.
	return s.hasInFlightCommandLocked(w.nodeID) && elapsed <= s.predictTimeout+s.activeTTL
}

// TouchWorker refreshes a worker's liveness timestamp during auxiliary agent
// callbacks such as streaming large model weights.
func (s *Service) TouchWorker(nodeID int64) {
	if nodeID <= 0 {
		return
	}
	s.mu.Lock()
	if w, ok := s.workers[nodeID]; ok {
		w.lastSeen = s.now()
	}
	s.mu.Unlock()
}

func wakeWorker(w *workerState) {
	if w == nil || w.notify == nil {
		return
	}
	select {
	case w.notify <- struct{}{}:
	default:
	}
}

// ListWorkers returns all registered compute nodes enriched with live GPU
// memory stats and interactive inference worker warm states.
func (s *Service) ListWorkers(ctx context.Context) (WorkersResponse, error) {
	nodes, err := s.compute.List(ctx)
	if err != nil {
		return WorkersResponse{}, err
	}
	now := s.now()

	type snap struct {
		ready      bool
		busy       bool
		queueDepth int
		warm       *AgentWarmState
	}
	snaps := make(map[int64]snap, len(nodes))
	s.mu.Lock()
	for _, n := range nodes {
		w := s.workers[n.ID]
		if w == nil {
			continue
		}
		var warmCopy *AgentWarmState
		if w.warmState != nil && w.warmState.State != "" && w.warmState.State != "idle" && w.warmState.ModelID > 0 {
			cp := *w.warmState
			warmCopy = &cp
		}
		snaps[n.ID] = snap{
			ready:      s.isWorkerActiveLocked(w, now),
			busy:       w.busy,
			queueDepth: len(w.queue),
			warm:       warmCopy,
		}
	}
	s.mu.Unlock()

	modelTitles := make(map[int64]string)
	resolveModelTitle := func(modelID int64) string {
		if title, ok := modelTitles[modelID]; ok {
			return title
		}
		if s.models == nil || modelID <= 0 {
			return ""
		}
		m, err := s.models.GetModel(ctx, modelID)
		if err != nil {
			modelTitles[modelID] = fmt.Sprintf("模型 #%d", modelID)
			return modelTitles[modelID]
		}
		title := fmt.Sprintf("%s v%d", m.Project.Name, m.Version)
		modelTitles[modelID] = title
		return title
	}

	out := WorkersResponse{
		Nodes: make([]WorkerNode, 0, len(nodes)),
	}
	for _, n := range nodes {
		online := n.Status == compute.StatusOnline
		st := snaps[n.ID]
		ready := online && st.ready
		if ready {
			out.WorkersOnline++
		}
		wn := WorkerNode{
			ID:             n.ID,
			Name:           n.Name,
			Online:         online,
			InferenceReady: ready,
			Busy:           ready && st.busy,
			QueueDepth:     st.queueDepth,
			GPUs:           extractNodeGPUs(n),
		}
		if ready && st.warm != nil {
			rem := 0
			if st.warm.IdleTTLSeconds > 0 && st.warm.LastUsedAt != nil {
				elapsed := int(now.Sub(*st.warm.LastUsedAt).Seconds())
				if elapsed < 0 {
					elapsed = 0
				}
				rem = st.warm.IdleTTLSeconds - elapsed
				if rem < 0 {
					rem = 0
				}
			}
			wn.WarmModel = &WarmModelState{
				State:                st.warm.State,
				ModelID:              st.warm.ModelID,
				ModelTitle:           resolveModelTitle(st.warm.ModelID),
				Task:                 st.warm.Task,
				Device:               st.warm.Device,
				DeviceName:           st.warm.DeviceName,
				LoadedAt:             st.warm.LoadedAt,
				LastUsedAt:           st.warm.LastUsedAt,
				IdleTTLSeconds:       st.warm.IdleTTLSeconds,
				IdleRemainingSeconds: rem,
			}
		}
		out.Nodes = append(out.Nodes, wn)
	}
	return out, nil
}

// Predict validates an uploaded image and inference options, dispatches the
// request to the optimal warm-resident trainer worker, and waits for results.
func (s *Service) Predict(ctx context.Context, in PredictInput) (PredictResponse, error) {
	if in.ModelID <= 0 {
		return PredictResponse{}, &Error{Kind: ErrInvalid, Message: "请选择要测试的模型"}
	}
	if len(in.ImageBytes) == 0 {
		return PredictResponse{}, &Error{Kind: ErrInvalid, Message: "请上传要推理的图片"}
	}
	if len(in.ImageBytes) > MaxImageBytes {
		return PredictResponse{}, newError(ErrTooLarge, "单张图片大小不能超过 %d MiB", MaxImageBytes>>20)
	}

	m, err := s.models.GetModel(ctx, in.ModelID)
	if err != nil {
		return PredictResponse{}, mapModelError(err)
	}
	if m.FileMissing {
		return PredictResponse{}, &Error{Kind: ErrConflict, Message: "该模型的权重文件（.pt）已丢失，无法执行推理测试"}
	}

	opts, err := normalizeOptions(m, in)
	if err != nil {
		return PredictResponse{}, err
	}

	nodeID, nodeName, err := s.pickTargetNode(ctx, m, in.NodeID, opts.Device)
	if err != nil {
		return PredictResponse{}, err
	}

	reqID := newRequestID()
	cmd := &AgentCommand{
		Kind:      CommandKindInfer,
		RequestID: reqID,
		Model: &AgentCommandModel{
			ID:          m.ID,
			ProjectID:   m.Project.ID,
			Version:     m.Version,
			YOLOVersion: m.YOLOVersion,
			Task:        m.Task,
			FileName:    m.FileName,
			SizeBytes:   m.SizeBytes,
			SHA256:      m.SHA256,
			DownloadURL: fmt.Sprintf("/api/v1/compute/agent/inference/models/%d/file", m.ID),
		},
		Options:   &opts,
		ImageURL:  fmt.Sprintf("/api/v1/compute/agent/inference/requests/%s/image", reqID),
		ResultURL: fmt.Sprintf("/api/v1/compute/agent/inference/requests/%s/result", reqID),
	}
	pc := &pendingCommand{
		id:          reqID,
		kind:        CommandKindInfer,
		targetNode:  nodeID,
		cmd:         cmd,
		imageBytes:  in.ImageBytes,
		contentType: in.ContentType,
		done:        make(chan commandOutcome, 1),
	}

	if err := s.enqueueCommand(nodeID, pc); err != nil {
		return PredictResponse{}, err
	}
	defer s.cleanupCommand(pc)

	timer := time.NewTimer(s.predictTimeout)
	defer timer.Stop()

	select {
	case outcome := <-pc.done:
		if !outcome.ok {
			msg := strings.TrimSpace(outcome.errMsg)
			if msg == "" {
				msg = "模型推理失败"
			}
			return PredictResponse{}, &Error{Kind: ErrConflict, Message: msg, Detail: outcome.detail}
		}
		if outcome.result == nil {
			return PredictResponse{}, &Error{Kind: ErrConflict, Message: "训练节点返回了空的推理结果"}
		}
		return buildPredictResponse(reqID, m, nodeID, nodeName, opts, outcome.result), nil
	case <-ctx.Done():
		return PredictResponse{}, ctx.Err()
	case <-s.closing:
		return PredictResponse{}, &Error{Kind: ErrUnavailable, Message: "平台服务正在重启，请稍后重试"}
	case <-timer.C:
		return PredictResponse{}, &Error{Kind: ErrTimeout, Message: "推理等待超时，请检查训练节点负载或显卡状态后重试"}
	}
}

// Unload asks one node (nodeID > 0) or all warm nodes (nodeID == 0) to release
// their warm-loaded inference model and free GPU memory immediately.
func (s *Service) Unload(ctx context.Context, nodeID int64) (UnloadResponse, error) {
	if nodeID < 0 {
		return UnloadResponse{}, &Error{Kind: ErrInvalid, Message: "节点 ID 无效"}
	}
	nodes, err := s.compute.List(ctx)
	if err != nil {
		return UnloadResponse{}, err
	}
	nodeByID := make(map[int64]compute.Node, len(nodes))
	for _, n := range nodes {
		nodeByID[n.ID] = n
	}

	now := s.now()
	var targets []int64
	s.mu.Lock()
	if nodeID > 0 {
		n, exists := nodeByID[nodeID]
		if !exists {
			s.mu.Unlock()
			return UnloadResponse{}, &Error{Kind: ErrNotFound, Message: "所选训练节点不存在"}
		}
		if n.Status != compute.StatusOnline {
			s.mu.Unlock()
			return UnloadResponse{}, newError(ErrUnavailable, "所选训练节点「%s」当前离线", n.Name)
		}
		w := s.workers[nodeID]
		if !s.isWorkerActiveLocked(w, now) {
			s.mu.Unlock()
			return UnloadResponse{}, &Error{Kind: ErrUnavailable, Message: "所选训练节点当前未连接推理通道"}
		}
		targets = append(targets, nodeID)
	} else {
		for _, n := range nodes {
			if n.Status != compute.StatusOnline {
				continue
			}
			w := s.workers[n.ID]
			if s.isWorkerActiveLocked(w, now) && w.warmState != nil &&
				w.warmState.State != "" && w.warmState.State != "idle" {
				targets = append(targets, n.ID)
			}
		}
		slices.Sort(targets)
	}
	s.mu.Unlock()

	if len(targets) == 0 {
		return UnloadResponse{UnloadedNodes: []int64{}}, nil
	}

	var wg sync.WaitGroup
	var mu sync.Mutex
	unloaded := make([]int64, 0, len(targets))
	var firstErr error

	for _, tid := range targets {
		wg.Add(1)
		go func(target int64) {
			defer wg.Done()
			if err := s.unloadNode(ctx, target); err != nil {
				mu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				mu.Unlock()
				return
			}
			mu.Lock()
			unloaded = append(unloaded, target)
			mu.Unlock()
		}(tid)
	}
	wg.Wait()
	slices.Sort(unloaded)

	if len(unloaded) == 0 && firstErr != nil {
		return UnloadResponse{}, firstErr
	}
	return UnloadResponse{UnloadedNodes: unloaded}, nil
}

func (s *Service) unloadNode(ctx context.Context, nodeID int64) error {
	reqID := newRequestID()
	pc := &pendingCommand{
		id:         reqID,
		kind:       CommandKindUnload,
		targetNode: nodeID,
		cmd: &AgentCommand{
			Kind:      CommandKindUnload,
			RequestID: reqID,
			ResultURL: fmt.Sprintf("/api/v1/compute/agent/inference/requests/%s/result", reqID),
		},
		done: make(chan commandOutcome, 1),
	}
	if err := s.enqueueCommand(nodeID, pc); err != nil {
		return err
	}
	defer s.cleanupCommand(pc)

	timer := time.NewTimer(s.unloadTimeout)
	defer timer.Stop()
	select {
	case outcome := <-pc.done:
		if !outcome.ok {
			msg := strings.TrimSpace(outcome.errMsg)
			if msg == "" {
				msg = "释放显存失败"
			}
			return &Error{Kind: ErrConflict, Message: msg}
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-s.closing:
		return &Error{Kind: ErrUnavailable, Message: "平台服务正在关闭"}
	case <-timer.C:
		return &Error{Kind: ErrTimeout, Message: "释放显存超时，节点可能正忙于推理"}
	}
}

func (s *Service) enqueueCommand(nodeID int64, pc *pendingCommand) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	w := s.workers[nodeID]
	if !s.isWorkerActiveLocked(w, s.now()) {
		return &Error{Kind: ErrUnavailable, Message: "目标训练节点已断开推理通道，请刷新重试"}
	}
	if len(w.queue) >= MaxQueuedPerNode {
		return &Error{Kind: ErrConflict, Message: "该训练节点当前推理队列已满，请稍后再试"}
	}
	w.queue = append(w.queue, pc)
	s.commands[pc.id] = pc
	wakeWorker(w)
	return nil
}

func (s *Service) cleanupCommand(pc *pendingCommand) {
	s.mu.Lock()
	defer s.mu.Unlock()
	pc.finished = true
	pc.imageBytes = nil
	delete(s.commands, pc.id)
	if w, ok := s.workers[pc.targetNode]; ok {
		for i, item := range w.queue {
			if item == pc {
				w.queue = append(w.queue[:i], w.queue[i+1:]...)
				break
			}
		}
	}
}

// ---- Trainer Agent Endpoints Logic ----

// AgentPoll updates the node's live inference worker status and long-polls for
// the next command (infer or unload).
func (s *Service) AgentPoll(ctx context.Context, nodeID int64, in AgentPollInput) (*AgentCommand, error) {
	if math.IsNaN(in.WaitSeconds) || math.IsInf(in.WaitSeconds, 0) ||
		in.WaitSeconds < 0 || in.WaitSeconds > MaxClaimWait.Seconds() {
		return nil, newError(ErrInvalid, "wait_seconds 必须在 0–%d 之间", int(MaxClaimWait.Seconds()))
	}
	wait := time.Duration(in.WaitSeconds * float64(time.Second))

	s.mu.Lock()
	w := s.getOrCreateWorkerLocked(nodeID)
	// Supersede any stale long-poll connection from the same node so a dead
	// socket can never wake up and claim a newly enqueued command.
	if w.pollCancel != nil {
		close(w.pollCancel)
		w.pollCancel = nil
		w.notify = nil
	}
	w.lastSeen = s.now()
	w.capabilities = in.Capabilities
	w.busy = in.Busy
	if in.WarmState != nil {
		cp := *in.WarmState
		w.warmState = &cp
	} else {
		w.warmState = nil
	}

	// Each trainer inference worker executes one command sequentially. If it
	// polls again with busy=false while an older command is still marked
	// claimedBy this node (e.g. after a trainer crash/restart), fail that
	// orphaned command immediately instead of letting the caller wait for timeout.
	if !in.Busy {
		for id, pc := range s.commands {
			if pc.claimedBy == nodeID && !pc.finished {
				pc.finished = true
				pc.imageBytes = nil
				delete(s.commands, id)
				select {
				case pc.done <- commandOutcome{
					ok:     false,
					errMsg: "训练节点推理连接中断，请重试",
				}:
				default:
				}
			}
		}
	}

	if in.Busy {
		s.mu.Unlock()
		return nil, nil
	}

	if cmd := s.popNextCommandLocked(w); cmd != nil {
		s.mu.Unlock()
		return cmd, nil
	}
	if wait <= 0 {
		s.mu.Unlock()
		return nil, nil
	}
	notify := make(chan struct{}, 1)
	myCancel := make(chan struct{})
	w.notify = notify
	w.pollCancel = myCancel
	s.mu.Unlock()

	defer func() {
		s.mu.Lock()
		if w.pollCancel == myCancel {
			w.pollCancel = nil
			w.notify = nil
		}
		s.mu.Unlock()
	}()

	timer := time.NewTimer(wait)
	defer timer.Stop()

	for {
		select {
		case <-myCancel:
			return nil, nil
		case <-notify:
			s.mu.Lock()
			if w.pollCancel != myCancel {
				s.mu.Unlock()
				return nil, nil
			}
			w.lastSeen = s.now()
			cmd := s.popNextCommandLocked(w)
			s.mu.Unlock()
			if cmd != nil {
				return cmd, nil
			}
		case <-timer.C:
			s.mu.Lock()
			if w.pollCancel == myCancel {
				w.lastSeen = s.now()
			}
			s.mu.Unlock()
			return nil, nil
		case <-ctx.Done():
			return nil, nil
		case <-s.closing:
			return nil, nil
		}
	}
}

func (s *Service) popNextCommandLocked(w *workerState) *AgentCommand {
	for len(w.queue) > 0 {
		pc := w.queue[0]
		w.queue = w.queue[1:]
		if pc.finished {
			continue
		}
		pc.claimedBy = w.nodeID
		w.busy = true
		return pc.cmd
	}
	return nil
}

// AgentRequestImage retrieves the in-memory uploaded image bytes for an in-flight request.
func (s *Service) AgentRequestImage(nodeID int64, requestID string) ([]byte, string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if w, ok := s.workers[nodeID]; ok {
		w.lastSeen = s.now()
	}
	pc, ok := s.commands[requestID]
	if !ok || pc.finished {
		return nil, "", &Error{Kind: ErrNotFound, Message: "推理请求不存在或已取消"}
	}
	if pc.claimedBy != nodeID {
		return nil, "", &Error{Kind: ErrConflict, Message: "该推理请求不属于当前节点"}
	}
	ct := pc.contentType
	if ct == "" {
		ct = "application/octet-stream"
	}
	return pc.imageBytes, ct, nil
}

// AgentReportResult delivers the outcome of an infer or unload command back to the caller.
func (s *Service) AgentReportResult(nodeID int64, requestID string, in AgentResultInput) error {
	s.mu.Lock()
	pc, ok := s.commands[requestID]
	if ok && !pc.finished && pc.claimedBy != nodeID {
		s.mu.Unlock()
		return &Error{Kind: ErrConflict, Message: "该推理请求不属于当前节点"}
	}
	w := s.getOrCreateWorkerLocked(nodeID)
	w.lastSeen = s.now()
	w.busy = false
	if in.WarmState != nil {
		cp := *in.WarmState
		w.warmState = &cp
	}
	if !ok || pc.finished {
		s.mu.Unlock()
		return &Error{Kind: ErrNotFound, Message: "推理请求不存在或已结束"}
	}
	pc.finished = true
	pc.imageBytes = nil
	delete(s.commands, requestID)
	s.mu.Unlock()

	select {
	case pc.done <- commandOutcome{
		ok:     in.OK,
		errMsg: in.Error,
		detail: in.Detail,
		result: in.Result,
	}:
	default:
	}
	return nil
}

// OpenAgentModelFile opens the requested repository .pt file for trainer download.
func (s *Service) OpenAgentModelFile(ctx context.Context, modelID int64) (*model.File, error) {
	f, err := s.models.OpenModelFile(ctx, modelID)
	if err != nil {
		return nil, mapModelError(err)
	}
	return f, nil
}

// ---- Node Routing & Option Normalization ----

func (s *Service) pickTargetNode(ctx context.Context, m model.Model, requestedNodeID int64, requestedDevice string) (int64, string, error) {
	nodes, err := s.compute.List(ctx)
	if err != nil {
		return 0, "", err
	}
	nodeByID := make(map[int64]compute.Node, len(nodes))
	for _, n := range nodes {
		nodeByID[n.ID] = n
	}

	now := s.now()
	s.mu.Lock()
	defer s.mu.Unlock()

	if requestedNodeID > 0 {
		n, exists := nodeByID[requestedNodeID]
		if !exists {
			return 0, "", &Error{Kind: ErrNotFound, Message: "所选训练节点不存在"}
		}
		if n.Status != compute.StatusOnline {
			return 0, "", newError(ErrUnavailable, "所选训练节点「%s」当前离线", n.Name)
		}
		w := s.workers[requestedNodeID]
		if !s.isWorkerActiveLocked(w, now) {
			return 0, "", newError(ErrUnavailable, "所选训练节点「%s」暂未就绪推理通道（请确认已安装 PyTorch/Ultralytics 并升级训练节点）", n.Name)
		}
		return n.ID, n.Name, nil
	}

	requestedGPUIdx := parseCUDAIndex(requestedDevice)

	type candidate struct {
		node       compute.Node
		warmMatch  bool
		queueDepth int
		busy       bool
		freeMem    int64
	}
	var cands []candidate
	var readyCount int
	for _, n := range nodes {
		if n.Status != compute.StatusOnline {
			continue
		}
		w := s.workers[n.ID]
		if !s.isWorkerActiveLocked(w, now) {
			continue
		}
		readyCount++
		var freeMem int64
		if requestedGPUIdx >= 0 {
			gpuFree, hasGPU := nodeGPUFreeVRAM(n, requestedGPUIdx)
			if !hasGPU {
				continue
			}
			freeMem = gpuFree
		} else if requestedDevice != "cpu" {
			freeMem = maxNodeFreeVRAM(n)
		}

		warmMatch := false
		if w.warmState != nil &&
			(w.warmState.State == "ready" || w.warmState.State == "loading") &&
			w.warmState.ModelID == m.ID &&
			(w.warmState.SHA256 == "" || w.warmState.SHA256 == m.SHA256) {
			if requestedDevice == "" || requestedDevice == "auto" || strings.EqualFold(w.warmState.Device, requestedDevice) {
				warmMatch = true
			}
		}
		cands = append(cands, candidate{
			node:       n,
			warmMatch:  warmMatch,
			queueDepth: len(w.queue),
			busy:       w.busy,
			freeMem:    freeMem,
		})
	}
	if len(cands) == 0 {
		if readyCount > 0 && requestedGPUIdx >= 0 {
			return 0, "", newError(ErrUnavailable, "当前在线推理节点中未找到显卡 %s，请切换设备或指定计算节点", requestedDevice)
		}
		return 0, "", &Error{
			Kind:    ErrUnavailable,
			Message: "当前没有可用的推理测试节点：请确认至少有一个在线训练节点已安装 PyTorch / Ultralytics 并启动推理通道",
		}
	}

	slices.SortFunc(cands, func(a, b candidate) int {
		if a.warmMatch != b.warmMatch {
			if a.warmMatch {
				return -1
			}
			return 1
		}
		aLoad := a.queueDepth
		if a.busy {
			aLoad++
		}
		bLoad := b.queueDepth
		if b.busy {
			bLoad++
		}
		if aLoad != bLoad {
			return cmp.Compare(aLoad, bLoad)
		}
		if a.freeMem != b.freeMem {
			return cmp.Compare(b.freeMem, a.freeMem)
		}
		return cmp.Compare(a.node.ID, b.node.ID)
	})

	chosen := cands[0].node
	return chosen.ID, chosen.Name, nil
}

func normalizeOptions(m model.Model, in PredictInput) (AgentCommandOptions, error) {
	opts := AgentCommandOptions{
		Conf:        DefaultConfFloor,
		IoU:         DefaultIoU,
		MaxDet:      DefaultMaxDet,
		Postprocess: PostprocessAuto,
		Device:      "auto",
	}

	if in.Conf != nil {
		if math.IsNaN(*in.Conf) || math.IsInf(*in.Conf, 0) || *in.Conf < MinConf || *in.Conf > MaxConf {
			return opts, newError(ErrInvalid, "置信度阈值 conf 必须在 %.3f–%.2f 之间", MinConf, MaxConf)
		}
		opts.Conf = roundTo(*in.Conf, 4)
	}
	if in.IoU != nil {
		if math.IsNaN(*in.IoU) || math.IsInf(*in.IoU, 0) || *in.IoU < MinIoU || *in.IoU > MaxIoU {
			return opts, newError(ErrInvalid, "IoU 阈值 iou 必须在 %.2f–%.2f 之间", MinIoU, MaxIoU)
		}
		opts.IoU = roundTo(*in.IoU, 4)
	}
	if in.MaxDet != nil {
		if *in.MaxDet < MinMaxDet || *in.MaxDet > MaxMaxDet {
			return opts, newError(ErrInvalid, "最大检测数 max_det 必须在 %d–%d 之间", MinMaxDet, MaxMaxDet)
		}
		opts.MaxDet = *in.MaxDet
	}

	switch len(in.ImgSize) {
	case 0:
		size := 640
		if strings.EqualFold(m.Task, "classify") {
			size = 224
		}
		if m.Info.ImageSize != nil && *m.Info.ImageSize > 0 {
			size = roundImgSize(*m.Info.ImageSize)
		}
		opts.ImgSize = [2]int{size, size}
	case 1:
		opts.ImgSize = [2]int{in.ImgSize[0], in.ImgSize[0]}
	case 2:
		opts.ImgSize = [2]int{in.ImgSize[0], in.ImgSize[1]}
	default:
		return opts, &Error{Kind: ErrInvalid, Message: "输入尺寸 imgsz 应为单个整数或 [高, 宽]"}
	}
	for _, v := range opts.ImgSize {
		if v < MinImgSize || v > MaxImgSize || v%ImgSizeStride != 0 {
			return opts, newError(ErrInvalid, "输入尺寸必须在 %d–%d 之间且是 %d 的倍数（收到 %d）",
				MinImgSize, MaxImgSize, ImgSizeStride, v)
		}
	}

	pp := strings.ToLower(strings.TrimSpace(in.Postprocess))
	switch pp {
	case "", PostprocessAuto:
		opts.Postprocess = PostprocessAuto
	case PostprocessNMS, PostprocessEnd2End:
		opts.Postprocess = pp
	default:
		return opts, newError(ErrInvalid, "不支持的后处理模式 %q（仅支持 auto、nms、end2end）", in.Postprocess)
	}

	dev, err := normalizeDevice(in.Device)
	if err != nil {
		return opts, err
	}
	opts.Device = dev
	return opts, nil
}

func normalizeDevice(raw string) (string, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" || s == "auto" {
		return "auto", nil
	}
	if s == "cpu" {
		return "cpu", nil
	}
	if idx, err := strconv.Atoi(s); err == nil {
		if idx < 0 || idx > 64 {
			return "", &Error{Kind: ErrInvalid, Message: "显卡序号无效"}
		}
		return fmt.Sprintf("cuda:%d", idx), nil
	}
	if m := cudaDeviceRe.FindStringSubmatch(s); m != nil {
		idx, err := strconv.Atoi(m[1])
		if err != nil || idx < 0 || idx > 64 {
			return "", &Error{Kind: ErrInvalid, Message: "显卡序号无效"}
		}
		return fmt.Sprintf("cuda:%d", idx), nil
	}
	return "", newError(ErrInvalid, "不支持的推理设备 %q（请使用 auto、cpu 或 cuda:0）", raw)
}

func roundImgSize(size int) int {
	if size < MinImgSize {
		return MinImgSize
	}
	if size > MaxImgSize {
		return MaxImgSize
	}
	rem := size % ImgSizeStride
	if rem == 0 {
		return size
	}
	rounded := size + (ImgSizeStride - rem)
	if rounded > MaxImgSize {
		return MaxImgSize
	}
	return rounded
}

func roundTo(v float64, decimals int) float64 {
	p := math.Pow(10, float64(decimals))
	return math.Round(v*p) / p
}

func buildPredictResponse(
	reqID string,
	m model.Model,
	nodeID int64,
	nodeName string,
	opts AgentCommandOptions,
	res *AgentPredictResult,
) PredictResponse {
	task := res.Task
	if task == "" {
		task = m.Task
	}
	imgsz := res.ImgSize
	if imgsz[0] <= 0 || imgsz[1] <= 0 {
		imgsz = opts.ImgSize
	}
	classNames := res.ClassNames
	if len(classNames) == 0 {
		classNames = slices.Clone(m.Info.ClassNames)
	}
	if classNames == nil {
		classNames = []string{}
	}
	dets := res.Detections
	if dets == nil {
		dets = []Detection{}
	}
	cls := res.Classifications
	if cls == nil {
		cls = []Classification{}
	}
	return PredictResponse{
		RequestID:       reqID,
		ModelID:         m.ID,
		Task:            task,
		NodeID:          nodeID,
		NodeName:        nodeName,
		Device:          res.Device,
		DeviceName:      res.DeviceName,
		ColdStart:       res.ColdStart,
		UsedEnd2End:     res.UsedEnd2End,
		ImgSize:         imgsz,
		ConfFloor:       opts.Conf,
		IoU:             opts.IoU,
		MaxDet:          opts.MaxDet,
		Width:           res.Width,
		Height:          res.Height,
		ClassNames:      classNames,
		Detections:      dets,
		Classifications: cls,
		Speed:           res.Speed,
		Truncated:       res.Truncated,
	}
}

func extractNodeGPUs(n compute.Node) []WorkerGPU {
	metricsByIndex := make(map[int]compute.GPUMetrics)
	if n.Metrics != nil {
		for _, gm := range n.Metrics.GPUs {
			if gm.Index.Valid {
				metricsByIndex[int(gm.Index.V)] = gm
			}
		}
	}
	out := make([]WorkerGPU, 0, len(n.Hardware.GPUs))
	for i, g := range n.Hardware.GPUs {
		idx := i
		if g.Index.Valid {
			idx = int(g.Index.V)
		}
		item := WorkerGPU{
			Index: idx,
			Name:  g.Name,
		}
		if g.MemoryTotalBytes.Valid {
			v := g.MemoryTotalBytes.V
			item.MemoryTotalBytes = &v
		}
		if gm, ok := metricsByIndex[idx]; ok {
			if gm.MemoryTotalBytes.Valid && item.MemoryTotalBytes == nil {
				v := gm.MemoryTotalBytes.V
				item.MemoryTotalBytes = &v
			}
			if gm.MemoryUsedBytes.Valid {
				v := gm.MemoryUsedBytes.V
				item.MemoryUsedBytes = &v
			}
			if gm.UtilizationPercent.Valid {
				v := gm.UtilizationPercent.V
				item.UtilizationPercent = &v
			}
		}
		if item.MemoryTotalBytes != nil && item.MemoryUsedBytes != nil {
			free := *item.MemoryTotalBytes - *item.MemoryUsedBytes
			if free < 0 {
				free = 0
			}
			item.MemoryFreeBytes = &free
		}
		out = append(out, item)
	}
	return out
}

func parseCUDAIndex(device string) int {
	m := cudaDeviceRe.FindStringSubmatch(strings.ToLower(strings.TrimSpace(device)))
	if m == nil {
		return -1
	}
	idx, err := strconv.Atoi(m[1])
	if err != nil || idx < 0 {
		return -1
	}
	return idx
}

func nodeGPUFreeVRAM(n compute.Node, idx int) (int64, bool) {
	gpus := extractNodeGPUs(n)
	for _, g := range gpus {
		if g.Index == idx {
			if g.MemoryFreeBytes != nil {
				return *g.MemoryFreeBytes, true
			}
			if g.MemoryTotalBytes != nil {
				return *g.MemoryTotalBytes, true
			}
			return 0, true
		}
	}
	return 0, false
}

func maxNodeFreeVRAM(n compute.Node) int64 {
	var best int64
	for _, g := range extractNodeGPUs(n) {
		if g.MemoryFreeBytes != nil && *g.MemoryFreeBytes > best {
			best = *g.MemoryFreeBytes
		} else if g.MemoryFreeBytes == nil && g.MemoryTotalBytes != nil && *g.MemoryTotalBytes > best {
			best = *g.MemoryTotalBytes
		}
	}
	return best
}

func mapModelError(err error) error {
	if err == nil {
		return nil
	}
	var me *model.Error
	if errors.As(err, &me) {
		switch me.Kind {
		case model.ErrNotFound:
			return &Error{Kind: ErrNotFound, Message: me.Message}
		case model.ErrInvalid:
			return &Error{Kind: ErrInvalid, Message: me.Message}
		case model.ErrConflict:
			return &Error{Kind: ErrConflict, Message: me.Message}
		default:
			return &Error{Kind: ErrBadRequest, Message: me.Message}
		}
	}
	return err
}

func newRequestID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("inf-%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}
