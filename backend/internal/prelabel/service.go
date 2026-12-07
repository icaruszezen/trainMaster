package prelabel

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/review"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

const (
	leaseDuration       = 90 * time.Second
	maxTaskAttempts     = 3
	leaseCheckInterval  = 15 * time.Second
	cleanupInterval     = time.Hour
	exportTicketTTL     = time.Hour
	maxDatasetsPerJob   = 50
	maxImagesPerJob     = 200_000
	maxPipelineSteps    = 16
	maxJobNameRunes     = 64
	maxJobDescRunes     = 500
	maxErrorRunes       = 500
	maxErrorDetailRunes = 8000
)

// Options holds the dependencies of prelabel.Service.
type Options struct {
	DB         *pgxpool.Pool
	Storage    *storage.Storage
	Logger     *slog.Logger
	Datasets   *dataset.Service
	Projects   *project.Service
	Models     *model.Service
	Reviews    *review.Service
	HTTPClient *http.Client
	Now        func() time.Time
	DiskUsage  func() (storage.Usage, error)
}

// Service implements intelligent pre-annotation: VLM presets, model & weight
// management, standalone model invocation, multi-step batch orchestration, and
// automatic review creation.
type Service struct {
	db         *pgxpool.Pool
	storage    *storage.Storage
	log        *slog.Logger
	datasets   *dataset.Service
	projects   *project.Service
	models     *model.Service
	reviews    *review.Service
	httpClient *http.Client
	clock      func() time.Time
	usage      func() (storage.Usage, error)

	base    context.Context
	stop    context.CancelFunc
	loops   sync.WaitGroup
	jobs    sync.WaitGroup
	vlmMu   sync.Mutex
	vlmRun  map[int64]context.CancelFunc // active Go VLM or served-step runners by job ID
	invMu   sync.Mutex
	invWait map[int64][]chan struct{} // waiters for synchronous single-model invocations
	srvMu   sync.Mutex
	srvWait map[int64][]chan struct{} // waiters for trainer desired-service long-poll by node ID
	expMu   sync.Mutex
	exports map[string]exportEntry
}

type exportEntry struct {
	jobID     int64
	what      string
	fileName  string
	expiresAt time.Time
}

// NewService creates a prelabel Service and registers its task sources with
// o.Models (invoke first for interactive responsiveness, then batch step,
// then weight download).
func NewService(o Options) *Service {
	log := o.Logger
	if log == nil {
		log = slog.Default()
	}
	s := &Service{
		db:         o.DB,
		storage:    o.Storage,
		log:        log,
		datasets:   o.Datasets,
		projects:   o.Projects,
		models:     o.Models,
		reviews:    o.Reviews,
		httpClient: o.HTTPClient,
		clock:      o.Now,
		usage:      o.DiskUsage,
		base:       context.Background(),
		vlmRun:     map[int64]context.CancelFunc{},
		invWait:    map[int64][]chan struct{}{},
		srvWait:    map[int64][]chan struct{}{},
		exports:    map[string]exportEntry{},
	}
	if s.clock == nil {
		s.clock = time.Now
	}
	if s.usage == nil && o.Storage != nil {
		s.usage = o.Storage.Usage
	}
	if s.models != nil {
		s.models.AddTaskSource(taskSourceAdapter{kind: TaskKindInvoke, claim: s.claimInvoke})
		s.models.AddTaskSource(taskSourceAdapter{kind: TaskKindStep, claim: s.claimStep})
		s.models.AddTaskSource(taskSourceAdapter{kind: TaskKindWeightDownload, claim: s.claimWeightDownload})
	}
	return s
}

type taskSourceAdapter struct {
	kind  string
	claim func(ctx context.Context, nodeID int64) (any, error)
}

func (a taskSourceAdapter) Kind() string { return a.kind }
func (a taskSourceAdapter) Claim(ctx context.Context, nodeID int64) (any, error) {
	return a.claim(ctx, nodeID)
}

// Start prepares prelabel directories, recovers any interrupted VLM jobs, and
// launches lease recovery & cleanup loops.
func (s *Service) Start(ctx context.Context) error {
	if s.storage != nil {
		for _, sub := range []string{"models", "jobs", "tmp"} {
			if err := os.MkdirAll(filepath.Join(s.storage.Dir(storage.Prelabel), sub), 0o755); err != nil {
				return fmt.Errorf("create prelabel %s dir: %w", sub, err)
			}
		}
	}
	s.base, s.stop = context.WithCancel(ctx)
	// Resume any server-side VLM jobs that were queued or running before restart.
	s.resumeServerVLMJobs(ctx)

	s.loops.Add(1)
	go func() {
		defer s.loops.Done()
		leaseTick := time.NewTicker(leaseCheckInterval)
		cleanTick := time.NewTicker(cleanupInterval)
		defer leaseTick.Stop()
		defer cleanTick.Stop()
		for {
			select {
			case <-s.base.Done():
				return
			case <-leaseTick.C:
				s.expireLeases(s.base)
			case <-cleanTick.C:
				s.cleanExpiredExports()
			}
		}
	}()
	return nil
}

// Stop stops background loops and active VLM runners cleanly.
func (s *Service) Stop() {
	if s.stop != nil {
		s.stop()
	}
	s.vlmMu.Lock()
	for _, cancel := range s.vlmRun {
		cancel()
	}
	s.vlmMu.Unlock()
	s.loops.Wait()
	s.jobs.Wait()
}

func (s *Service) checkDiskSpace(needBytes int64) error {
	if s.usage == nil {
		return nil
	}
	u, err := s.usage()
	if err != nil || u.TotalBytes == 0 {
		return nil
	}
	if int64(u.FreeBytes) < needBytes {
		return &Error{Kind: ErrInsufficientStorage, Message: "磁盘可用空间不足，无法接收权重文件"}
	}
	return nil
}

// ReportCapabilities saves the prelabel model runtimes & local weights reported by a training node.
func (s *Service) ReportCapabilities(ctx context.Context, nodeID int64, in NodeCapabilitiesInput) error {
	caps := in.Capabilities
	if caps == nil {
		caps = map[string]NodeModelCapability{}
	}
	clean := make(map[string]NodeModelCapability, len(caps))
	for k, v := range caps {
		if IsLocalModel(k) {
			if v.Missing == nil {
				v.Missing = []string{}
			}
			clean[k] = v
		}
	}
	pMin, pMax := in.ServePortMin, in.ServePortMax
	if pMin < 1024 || pMin > 65535 {
		pMin = defaultServePortMin
	}
	if pMax < pMin || pMax > 65535 {
		pMax = defaultServePortMax
	}
	_, err := s.db.Exec(ctx, `INSERT INTO prelabel_node_capabilities (node_id, models_dir, capabilities, serve_host, serve_port_min, serve_port_max, reported_at)
		VALUES ($1, $2, $3, $4, $5, $6, now())
		ON CONFLICT (node_id) DO UPDATE
		SET models_dir = EXCLUDED.models_dir,
			capabilities = EXCLUDED.capabilities,
			serve_host = CASE WHEN EXCLUDED.serve_host <> '' THEN EXCLUDED.serve_host ELSE prelabel_node_capabilities.serve_host END,
			serve_port_min = EXCLUDED.serve_port_min,
			serve_port_max = EXCLUDED.serve_port_max,
			reported_at = now()`,
		nodeID, strings.TrimSpace(in.ModelsDir), clean, strings.TrimSpace(in.ServeHost), pMin, pMax)
	return err
}

// ListModels returns the 11 models with live weight presence, active download, VLM preset count, and online node readiness.
func (s *Service) ListModels(ctx context.Context) ([]ModelStatus, error) {
	mdir := s.modelsDir()

	// Load online/recent node capability reports (within last 2 minutes).
	type nodeCapRow struct {
		nodeID   int64
		nodeName string
		caps     map[string]NodeModelCapability
	}
	nodeRows := []nodeCapRow{}
	if rows, err := s.db.Query(ctx, `SELECT c.node_id, n.name, c.capabilities
		FROM prelabel_node_capabilities c
		JOIN compute_nodes n ON n.id = c.node_id
		WHERE n.last_seen_at >= now() - interval '2 minutes'
		ORDER BY n.name, c.node_id`); err == nil {
		defer rows.Close()
		for rows.Next() {
			var r nodeCapRow
			if scanErr := rows.Scan(&r.nodeID, &r.nodeName, &r.caps); scanErr == nil {
				nodeRows = append(nodeRows, r)
			}
		}
	}

	// Load running persistent services count by model (only online nodes).
	runningServices := map[string]int{}
	if rows, err := s.db.Query(ctx, `SELECT s.model, count(*)
		FROM prelabel_services s
		JOIN compute_nodes n ON n.id = s.node_id
		WHERE s.status = 'running' AND s.desired_state = 'running'
			AND n.last_seen_at >= now() - interval '2 minutes'
		GROUP BY s.model`); err == nil {
		defer rows.Close()
		for rows.Next() {
			var mk string
			var cnt int
			if rows.Scan(&mk, &cnt) == nil {
				runningServices[mk] = cnt
			}
		}
	}

	// Load active weight downloads by model.
	activeDownloads := map[string]*WeightDownload{}
	if rows, err := s.db.Query(ctx, `SELECT DISTINCT ON (d.model) d.id, d.model, d.source, d.status, d.stage,
			d.progress_bytes, d.total_bytes, d.message, d.error, d.error_detail, d.node_id, n.name,
			d.created_at, d.updated_at, d.started_at, d.finished_at
		FROM prelabel_weight_downloads d
		LEFT JOIN compute_nodes n ON n.id = d.node_id
		WHERE d.status IN ('queued', 'running')
		ORDER BY d.model, d.id DESC`); err == nil {
		defer rows.Close()
		for rows.Next() {
			var wd WeightDownload
			var nodeID *int64
			var nodeName *string
			if scanErr := rows.Scan(&wd.ID, &wd.Model, &wd.Source, &wd.Status, &wd.Stage,
				&wd.ProgressBytes, &wd.TotalBytes, &wd.Message, &wd.Error, &wd.ErrorDetail,
				&nodeID, &nodeName, &wd.CreatedAt, &wd.UpdatedAt, &wd.StartedAt, &wd.FinishedAt); scanErr == nil {
				if nodeID != nil {
					wd.Node = &NodeRef{ID: *nodeID}
					if nodeName != nil {
						wd.Node.Name = *nodeName
					}
				}
				wd.CreatedAt, wd.UpdatedAt = wd.CreatedAt.UTC(), wd.UpdatedAt.UTC()
				wd.StartedAt, wd.FinishedAt = utcPtr(wd.StartedAt), utcPtr(wd.FinishedAt)
				cp := wd
				activeDownloads[wd.Model] = &cp
			}
		}
	}

	var vlmPresetsCount int
	_ = s.db.QueryRow(ctx, "SELECT count(*) FROM prelabel_vlm_presets").Scan(&vlmPresetsCount)

	stepWorkers := 0
	if s.models != nil {
		stepWorkers = s.models.WorkersOnline(TaskKindStep)
	}

	out := make([]ModelStatus, 0, len(ModelCatalog))
	for _, spec := range ModelCatalog {
		weightsReady, weightFiles := probeWeights(mdir, spec)
		st := ModelStatus{
			ModelSpec:            spec,
			WeightsReady:         weightsReady,
			WeightFiles:          weightFiles,
			ModelsDir:            mdir,
			WorkersOnline:        stepWorkers,
			RunningServicesCount: runningServices[spec.Key],
			NodeDetails:          []NodeModelReadiness{},
		}
		if spec.Key == ModelVLM {
			st.WeightsReady = vlmPresetsCount > 0
			st.VLMPresetsCount = vlmPresetsCount
			st.RuntimeReadyNodes = 1
			if vlmPresetsCount > 0 {
				st.FullReadyNodes = 1
			}
		} else {
			if ad := activeDownloads[spec.Key]; ad != nil {
				st.ActiveDownload = ad
			}
			for _, nr := range nodeRows {
				capInfo, ok := nr.caps[spec.Key]
				if !ok {
					continue
				}
				effectiveWeights := capInfo.WeightsReady || weightsReady
				if capInfo.RuntimeReady {
					st.RuntimeReadyNodes++
					if effectiveWeights {
						st.FullReadyNodes++
					}
				}
				st.NodeDetails = append(st.NodeDetails, NodeModelReadiness{
					NodeID:       nr.nodeID,
					NodeName:     nr.nodeName,
					RuntimeReady: capInfo.RuntimeReady,
					WeightsReady: effectiveWeights,
					Reason:       capInfo.Reason,
				})
			}
		}
		out = append(out, st)
	}
	return out, nil
}

// ListPresets returns the built-in recommended workflow presets.
func (s *Service) ListPresets() []WorkflowPreset {
	out := make([]WorkflowPreset, len(RecommendedPresets))
	copy(out, RecommendedPresets)
	return out
}

func (s *Service) nodeCanRunModel(ctx context.Context, nodeID int64, modelKey string) bool {
	var raw []byte
	err := s.db.QueryRow(ctx, "SELECT capabilities FROM prelabel_node_capabilities WHERE node_id = $1", nodeID).Scan(&raw)
	if errors.Is(err, pgx.ErrNoRows) {
		// Node hasn't sent capability report yet (e.g. test fake or fresh startup): allow claiming core models.
		return true
	}
	if err != nil {
		return true
	}
	var caps map[string]NodeModelCapability
	if err := json.Unmarshal(raw, &caps); err != nil || len(caps) == 0 {
		return true
	}
	info, ok := caps[modelKey]
	if ok {
		return info.RuntimeReady
	}
	// Backward-compatible capability fallbacks for nodes that haven't restarted since
	// yolo / domain_group were added to MODEL_SPECS:
	if modelKey == ModelYOLO {
		if y, yOk := caps[ModelYOLOE26]; yOk {
			return y.RuntimeReady
		}
	}
	if modelKey == ModelDomainGroup {
		if d, dOk := caps[ModelDINOv2]; dOk {
			return d.RuntimeReady
		}
	}
	return false
}

func (s *Service) expireLeases(ctx context.Context) {
	// 1. Requeue or fail expired prelabel_jobs (GPU steps).
	if rows, err := s.db.Query(ctx, `UPDATE prelabel_jobs
		SET status = CASE WHEN attempts < $1 THEN 'queued' ELSE 'failed' END,
			stage = '', node_id = NULL, lease_expires_at = NULL,
			error = CASE WHEN attempts < $1 THEN error ELSE '训练节点在预标注执行过程中失去联系（已尝试 3 次）' END,
			finished_at = CASE WHEN attempts < $1 THEN NULL ELSE now() END,
			updated_at = now()
		WHERE status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < now()
		RETURNING id, status`, maxTaskAttempts); err == nil {
		requeued := false
		for rows.Next() {
			var id int64
			var st string
			if rows.Scan(&id, &st) == nil {
				s.log.Warn("prelabel job lease expired", "job_id", id, "new_status", st)
				if st == StatusQueued {
					requeued = true
				}
			}
		}
		rows.Close()
		if requeued && s.models != nil {
			s.models.NotifyTasks()
		}
	}

	// 2. Requeue or fail expired single-model invocations.
	if rows, err := s.db.Query(ctx, `UPDATE prelabel_invocations
		SET status = CASE WHEN attempts < $1 THEN 'queued' ELSE 'failed' END,
			node_id = NULL, lease_expires_at = NULL,
			error = CASE WHEN attempts < $1 THEN error ELSE '训练节点在单图调用过程中失去联系' END,
			finished_at = CASE WHEN attempts < $1 THEN NULL ELSE now() END
		WHERE status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < now()
		RETURNING id, status`, maxTaskAttempts); err == nil {
		requeued := false
		for rows.Next() {
			var id int64
			var st string
			if rows.Scan(&id, &st) == nil {
				if st == StatusQueued {
					requeued = true
				} else {
					s.notifyInvocation(id)
				}
			}
		}
		rows.Close()
		if requeued && s.models != nil {
			s.models.NotifyTasks()
		}
	}

	// 3. Requeue or fail expired weight downloads.
	if tag, err := s.db.Exec(ctx, `UPDATE prelabel_weight_downloads
		SET status = CASE WHEN attempts < $1 THEN 'queued' ELSE 'failed' END,
			node_id = NULL, lease_expires_at = NULL,
			error = CASE WHEN attempts < $1 THEN error ELSE '训练节点在下载权重过程中失去联系' END,
			finished_at = CASE WHEN attempts < $1 THEN NULL ELSE now() END,
			updated_at = now()
		WHERE status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < now()`, maxTaskAttempts); err == nil && tag.RowsAffected() > 0 && s.models != nil {
		s.models.NotifyTasks()
	}
}

func (s *Service) notifyInvocation(id int64) {
	s.invMu.Lock()
	chans := s.invWait[id]
	delete(s.invWait, id)
	s.invMu.Unlock()
	for _, ch := range chans {
		close(ch)
	}
}

func (s *Service) waitInvocation(ctx context.Context, id int64, timeout time.Duration) {
	ch := make(chan struct{})
	s.invMu.Lock()
	s.invWait[id] = append(s.invWait[id], ch)
	s.invMu.Unlock()
	// Check immediately in case it finished right before registration.
	var status string
	if err := s.db.QueryRow(ctx, "SELECT status FROM prelabel_invocations WHERE id = $1", id).Scan(&status); err == nil && (status == StatusSucceeded || status == StatusFailed) {
		return
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-ch:
	case <-timer.C:
	case <-ctx.Done():
	}
}

func (s *Service) cleanExpiredExports() {
	now := s.clock()
	s.expMu.Lock()
	defer s.expMu.Unlock()
	for tok, e := range s.exports {
		if now.After(e.expiresAt) {
			delete(s.exports, tok)
		}
	}
}

func randomToken() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func utcPtr(t *time.Time) *time.Time {
	if t == nil {
		return nil
	}
	u := t.UTC()
	return &u
}

func leaseSec() int { return int(leaseDuration / time.Second) }

// Parameter extraction helpers for map[string]any step params.
func strParam(m map[string]any, key, def string) string {
	if m == nil {
		return def
	}
	v, ok := m[key]
	if !ok || v == nil {
		return def
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprint(v)
}

func intParam(m map[string]any, key string, def int) int {
	if m == nil {
		return def
	}
	v, ok := m[key]
	if !ok || v == nil {
		return def
	}
	switch n := v.(type) {
	case int:
		return n
	case int64:
		return int(n)
	case float64:
		return int(n)
	case json.Number:
		if i, err := n.Int64(); err == nil {
			return int(i)
		}
	}
	return def
}

func int64Param(m map[string]any, key string, def int64) int64 {
	if m == nil {
		return def
	}
	v, ok := m[key]
	if !ok || v == nil {
		return def
	}
	switch n := v.(type) {
	case int:
		return int64(n)
	case int64:
		return n
	case float64:
		return int64(n)
	case json.Number:
		if i, err := n.Int64(); err == nil {
			return i
		}
	}
	return def
}

func boolParam(m map[string]any, key string, def bool) bool {
	if m == nil {
		return def
	}
	v, ok := m[key]
	if !ok || v == nil {
		return def
	}
	if b, ok := v.(bool); ok {
		return b
	}
	return def
}

func strSliceParam(m map[string]any, key string) []string {
	if m == nil {
		return nil
	}
	v, ok := m[key]
	if !ok || v == nil {
		return nil
	}
	switch arr := v.(type) {
	case []string:
		return arr
	case []any:
		out := make([]string, 0, len(arr))
		for _, it := range arr {
			if s, ok := it.(string); ok && strings.TrimSpace(s) != "" {
				out = append(out, strings.TrimSpace(s))
			}
		}
		return out
	}
	return nil
}
