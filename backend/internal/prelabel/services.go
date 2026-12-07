package prelabel

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

const (
	defaultServePortMin = 18100
	defaultServePortMax = 18199
	maxServiceNameRunes = 64
	maxServiceLogRunes  = 16000
	nodeOnlineWindow    = 2 * time.Minute
)

var cudaDeviceRe = regexp.MustCompile(`^cuda:(\d+)$`)

// normalizeServeDevice validates and canonicalizes a device specifier ("cpu", "0", "cuda:0", etc.).
func normalizeServeDevice(raw string) (string, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return "cuda:0", nil
	}
	if s == "cpu" {
		return "cpu", nil
	}
	if _, err := strconv.Atoi(s); err == nil {
		idx, _ := strconv.Atoi(s)
		if idx < 0 || idx > 64 {
			return "", &Error{Kind: ErrInvalid, Message: "显卡序号无效"}
		}
		return fmt.Sprintf("cuda:%d", idx), nil
	}
	if m := cudaDeviceRe.FindStringSubmatch(s); m != nil {
		idx, _ := strconv.Atoi(m[1])
		if idx < 0 || idx > 64 {
			return "", &Error{Kind: ErrInvalid, Message: "显卡序号无效"}
		}
		return fmt.Sprintf("cuda:%d", idx), nil
	}
	return "", newError(ErrInvalid, "不支持的设备格式 %q（请使用 cuda:0、cuda:1 或 cpu）", raw)
}

func parseCUDAIndex(device string) (int, bool) {
	m := cudaDeviceRe.FindStringSubmatch(strings.ToLower(strings.TrimSpace(device)))
	if m == nil {
		return 0, false
	}
	idx, err := strconv.Atoi(m[1])
	if err != nil {
		return 0, false
	}
	return idx, true
}

func generateServiceAPIKey() string {
	return "tm_pl_" + randomToken() + randomToken()[:8]
}

// isLikelyDockerInternalIP identifies container-bridge private IPs (172.16.0.0/12)
// that are reachable inside Docker Compose but typically not from external LAN hosts.
func isLikelyDockerInternalIP(raw string) bool {
	addr, err := netip.ParseAddr(strings.TrimSpace(raw))
	if err != nil {
		return false
	}
	addr = addr.Unmap()
	if !addr.Is4() {
		return false
	}
	b := addr.As4()
	return b[0] == 172 && b[1] >= 16 && b[1] <= 31
}

type nodeHardwareSnapshot struct {
	InContainer bool `json:"in_container"`
	GPUs        []struct {
		Index            *int64 `json:"index"`
		Name             string `json:"name"`
		MemoryTotalBytes *int64 `json:"memory_total_bytes"`
	} `json:"gpus"`
}

type nodeMetricsSnapshot struct {
	GPUs []struct {
		Index              *int64   `json:"index"`
		UtilizationPercent *float64 `json:"utilization_percent"`
		MemoryUsedBytes    *int64   `json:"memory_used_bytes"`
		MemoryTotalBytes   *int64   `json:"memory_total_bytes"`
		TemperatureC       *float64 `json:"temperature_c"`
		ProcessCount       *int64   `json:"process_count"`
	} `json:"gpus"`
}

type nodeEnvSnapshot struct {
	Accelerator string `json:"accelerator"`
}

func (s *Service) notifyNodeServices(nodeID int64) {
	s.srvMu.Lock()
	chans := s.srvWait[nodeID]
	delete(s.srvWait, nodeID)
	s.srvMu.Unlock()
	for _, ch := range chans {
		close(ch)
	}
}

// WaitNodeServiceChange blocks until desired services on nodeID change, timeout elapses, or ctx ends.
func (s *Service) WaitNodeServiceChange(ctx context.Context, nodeID int64, timeout time.Duration) {
	if timeout <= 0 {
		return
	}
	ch := make(chan struct{})
	s.srvMu.Lock()
	s.srvWait[nodeID] = append(s.srvWait[nodeID], ch)
	s.srvMu.Unlock()
	defer func() {
		s.srvMu.Lock()
		list := s.srvWait[nodeID]
		for i, c := range list {
			if c == ch {
				s.srvWait[nodeID] = append(list[:i], list[i+1:]...)
				break
			}
		}
		if len(s.srvWait[nodeID]) == 0 {
			delete(s.srvWait, nodeID)
		}
		s.srvMu.Unlock()
	}()
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-ch:
	case <-timer.C:
	case <-ctx.Done():
	}
}

// ListServeNodes returns all registered compute nodes with live GPU memory/utilization,
// port ranges, used ports, prelabel capabilities, and currently deployed model services.
func (s *Service) ListServeNodes(ctx context.Context) ([]ServeNodeSummary, error) {
	rows, err := s.db.Query(ctx, `SELECT n.id, n.name, n.hostname, n.address, n.last_seen_at,
			n.hardware, n.environment, n.metrics,
			coalesce(c.serve_host, ''), coalesce(c.serve_port_min, $1), coalesce(c.serve_port_max, $2),
			coalesce(c.capabilities, '{}'::jsonb)
		FROM compute_nodes n
		LEFT JOIN prelabel_node_capabilities c ON c.node_id = n.id
		ORDER BY n.name, n.id`, defaultServePortMin, defaultServePortMax)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	now := s.clock()
	nodes := []ServeNodeSummary{}
	byID := map[int64]*ServeNodeSummary{}
	for rows.Next() {
		var (
			id         int64
			name, host string
			addr       string
			lastSeen   time.Time
			hwRaw      []byte
			envRaw     []byte
			metricsRaw []byte
			serveHost  string
			pMin, pMax int
			capsRaw    []byte
		)
		if err := rows.Scan(&id, &name, &host, &addr, &lastSeen, &hwRaw, &envRaw, &metricsRaw, &serveHost, &pMin, &pMax, &capsRaw); err != nil {
			return nil, err
		}
		if pMin < 1024 || pMin > 65535 {
			pMin = defaultServePortMin
		}
		if pMax < pMin || pMax > 65535 {
			pMax = defaultServePortMax
		}
		var hw nodeHardwareSnapshot
		_ = json.Unmarshal(hwRaw, &hw)
		var env nodeEnvSnapshot
		_ = json.Unmarshal(envRaw, &env)
		var met nodeMetricsSnapshot
		_ = json.Unmarshal(metricsRaw, &met)
		caps := map[string]NodeModelCapability{}
		_ = json.Unmarshal(capsRaw, &caps)

		metByIdx := map[int64]int{}
		for i, gm := range met.GPUs {
			if gm.Index != nil {
				metByIdx[*gm.Index] = i
			}
		}

		gpus := make([]ServeNodeGPU, 0, len(hw.GPUs))
		for i, g := range hw.GPUs {
			idx := int64(i)
			if g.Index != nil {
				idx = *g.Index
			}
			item := ServeNodeGPU{
				Index:            idx,
				Name:             g.Name,
				MemoryTotalBytes: g.MemoryTotalBytes,
				Services:         []ServiceBadge{},
			}
			if mi, ok := metByIdx[idx]; ok {
				gm := met.GPUs[mi]
				item.UtilizationPercent = gm.UtilizationPercent
				item.MemoryUsedBytes = gm.MemoryUsedBytes
				if gm.MemoryTotalBytes != nil {
					item.MemoryTotalBytes = gm.MemoryTotalBytes
				}
				item.TemperatureC = gm.TemperatureC
				item.ProcessCount = gm.ProcessCount
			}
			if item.MemoryTotalBytes != nil && item.MemoryUsedBytes != nil {
				free := *item.MemoryTotalBytes - *item.MemoryUsedBytes
				if free < 0 {
					free = 0
				}
				item.MemoryFreeBytes = &free
			}
			gpus = append(gpus, item)
		}

		acc := env.Accelerator
		if acc == "" {
			if len(gpus) > 0 {
				acc = "cuda"
			} else {
				acc = "cpu"
			}
		}
		nodes = append(nodes, ServeNodeSummary{
			ID:           id,
			Name:         name,
			Hostname:     host,
			Address:      addr,
			Online:       now.Sub(lastSeen) <= nodeOnlineWindow,
			InContainer:  hw.InContainer,
			Accelerator:  acc,
			ServeHost:    serveHost,
			ServePortMin: pMin,
			ServePortMax: pMax,
			UsedPorts:    []int{},
			GPUs:         gpus,
			CPUServices:  []ServiceBadge{},
			Capabilities: caps,
		})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	for i := range nodes {
		byID[nodes[i].ID] = &nodes[i]
	}

	// Attach existing services and compute used/suggested ports per node.
	srows, err := s.db.Query(ctx, `SELECT id, name, model, node_id, device, port, status
		FROM prelabel_services ORDER BY port, id`)
	if err != nil {
		return nil, err
	}
	defer srows.Close()
	for srows.Next() {
		var (
			b      ServiceBadge
			nodeID int64
		)
		if err := srows.Scan(&b.ID, &b.Name, &b.Model, &nodeID, &b.Device, &b.Port, &b.Status); err != nil {
			return nil, err
		}
		n := byID[nodeID]
		if n == nil {
			continue
		}
		n.UsedPorts = append(n.UsedPorts, b.Port)
		if idx, ok := parseCUDAIndex(b.Device); ok {
			matched := false
			for gi := range n.GPUs {
				if n.GPUs[gi].Index == int64(idx) {
					n.GPUs[gi].Services = append(n.GPUs[gi].Services, b)
					matched = true
					break
				}
			}
			if !matched {
				n.CPUServices = append(n.CPUServices, b)
			}
		} else {
			n.CPUServices = append(n.CPUServices, b)
		}
	}
	if err := srows.Err(); err != nil {
		return nil, err
	}

	for i := range nodes {
		nodes[i].SuggestedPort = pickFreePort(nodes[i].ServePortMin, nodes[i].ServePortMax, nodes[i].UsedPorts)
	}
	return nodes, nil
}

func pickFreePort(minPort, maxPort int, used []int) int {
	if minPort < 1024 {
		minPort = defaultServePortMin
	}
	if maxPort < minPort || maxPort > 65535 {
		maxPort = defaultServePortMax
	}
	usedSet := make(map[int]bool, len(used))
	for _, p := range used {
		usedSet[p] = true
	}
	for p := minPort; p <= maxPort; p++ {
		if !usedSet[p] {
			return p
		}
	}
	for p := maxPort + 1; p <= 65535; p++ {
		if !usedSet[p] {
			return p
		}
	}
	return minPort
}

const serviceSelectSQL = `SELECT s.id, s.name, s.model, s.node_id, n.name, n.address, n.last_seen_at, n.hardware,
		s.device, s.actual_device, s.port, s.desired_state, s.status, s.auto_start, s.idle_timeout_minutes,
		s.default_params, s.ok_dataset_id, coalesce(d.name, ''), s.ok_image_ids,
		s.auth_enabled, s.api_key, s.advertised_host, coalesce(c.serve_host, ''),
		s.memory_bank_size, s.requests_total, s.avg_latency_ms, s.last_request_at,
		s.restart_count, s.error, s.error_detail, s.log_tail, s.config_version,
		s.started_at, s.stopped_at, s.last_heartbeat_at, s.created_at, s.updated_at
	FROM prelabel_services s
	JOIN compute_nodes n ON n.id = s.node_id
	LEFT JOIN prelabel_node_capabilities c ON c.node_id = s.node_id
	LEFT JOIN datasets d ON d.id = s.ok_dataset_id AND d.deleted_at IS NULL`

func (s *Service) scanModelService(row pgx.Row, revealKey bool) (ModelService, string, error) {
	var (
		svc          ModelService
		lastSeen     time.Time
		hwRaw        []byte
		rawKey       string
		capServeHost string
	)
	err := row.Scan(
		&svc.ID, &svc.Name, &svc.Model, &svc.NodeID, &svc.NodeName, &svc.NodeAddress, &lastSeen, &hwRaw,
		&svc.Device, &svc.ActualDevice, &svc.Port, &svc.DesiredState, &svc.Status, &svc.AutoStart, &svc.IdleTimeoutMinutes,
		&svc.DefaultParams, &svc.OKDatasetID, &svc.OKDatasetName, &svc.OKImageIDs,
		&svc.AuthEnabled, &rawKey, &svc.AdvertisedHost, &capServeHost,
		&svc.MemoryBankSize, &svc.RequestsTotal, &svc.AvgLatencyMS, &svc.LastRequestAt,
		&svc.RestartCount, &svc.Error, &svc.ErrorDetail, &svc.LogTail, &svc.ConfigVersion,
		&svc.StartedAt, &svc.StoppedAt, &svc.LastHeartbeatAt, &svc.CreatedAt, &svc.UpdatedAt,
	)
	if errors.Is(err, pgx.ErrNoRows) {
		return ModelService{}, "", &Error{Kind: ErrNotFound, Message: "预标注模型服务不存在"}
	}
	if err != nil {
		return ModelService{}, "", err
	}
	if svc.DefaultParams == nil {
		svc.DefaultParams = map[string]any{}
	}
	if svc.OKImageIDs == nil {
		svc.OKImageIDs = []int64{}
	}
	svc.NodeOnline = s.clock().Sub(lastSeen) <= nodeOnlineWindow

	var hw nodeHardwareSnapshot
	_ = json.Unmarshal(hwRaw, &hw)
	svc.NodeInContainer = hw.InContainer
	if idx, ok := parseCUDAIndex(svc.Device); ok {
		for i, g := range hw.GPUs {
			gIdx := int64(i)
			if g.Index != nil {
				gIdx = *g.Index
			}
			if gIdx == int64(idx) {
				svc.GPUName = g.Name
				break
			}
		}
	}

	svc.HasAPIKey = rawKey != ""
	if rawKey != "" {
		svc.APIKeyMasked = maskAPIKey(rawKey)
		if revealKey {
			svc.APIKey = rawKey
		}
	}

	// Derive advertised direct URL & same-host Docker hint.
	advHost := strings.TrimSpace(svc.AdvertisedHost)
	if advHost == "" {
		advHost = strings.TrimSpace(capServeHost)
	}
	svc.AdvertisedHost = advHost
	if advHost != "" {
		svc.DirectURL = "http://" + net.JoinHostPort(advHost, strconv.Itoa(svc.Port))
	} else if hw.InContainer && isLikelyDockerInternalIP(svc.NodeAddress) {
		svc.SameHostDocker = true
		svc.DirectURL = ""
	} else if strings.TrimSpace(svc.NodeAddress) != "" {
		svc.DirectURL = "http://" + net.JoinHostPort(strings.TrimSpace(svc.NodeAddress), strconv.Itoa(svc.Port))
	}
	svc.ProxyPath = fmt.Sprintf("/api/v1/prelabel/services/%d", svc.ID)

	svc.CreatedAt, svc.UpdatedAt = svc.CreatedAt.UTC(), svc.UpdatedAt.UTC()
	svc.StartedAt = utcPtr(svc.StartedAt)
	svc.StoppedAt = utcPtr(svc.StoppedAt)
	svc.LastRequestAt = utcPtr(svc.LastRequestAt)
	svc.LastHeartbeatAt = utcPtr(svc.LastHeartbeatAt)
	return svc, rawKey, nil
}

// ListServices lists persistent prelabel model services with optional filtering.
func (s *Service) ListServices(ctx context.Context, q ListServicesQuery) ([]ModelService, error) {
	where := "WHERE true"
	args := []any{}
	add := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}
	if m := strings.TrimSpace(q.Model); m != "" {
		where += " AND s.model = " + add(m)
	}
	if q.NodeID > 0 {
		where += " AND s.node_id = " + add(q.NodeID)
	}
	if st := strings.TrimSpace(q.Status); st != "" {
		where += " AND s.status = " + add(st)
	}
	rows, err := s.db.Query(ctx, serviceSelectSQL+" "+where+" ORDER BY s.id DESC", args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []ModelService{}
	for rows.Next() {
		svc, _, err := s.scanModelService(rows, false)
		if err != nil {
			return nil, err
		}
		out = append(out, svc)
	}
	return out, rows.Err()
}

// GetService returns one persistent model service by ID.
func (s *Service) GetService(ctx context.Context, id int64) (ModelService, error) {
	svc, _, err := s.scanModelService(s.db.QueryRow(ctx, serviceSelectSQL+" WHERE s.id = $1", id), false)
	return svc, err
}

func (s *Service) getServiceWithSecret(ctx context.Context, id int64) (ModelService, string, error) {
	return s.scanModelService(s.db.QueryRow(ctx, serviceSelectSQL+" WHERE s.id = $1", id), true)
}

// RevealServiceAPIKey returns the service including its plaintext API key for copying into API clients.
func (s *Service) RevealServiceAPIKey(ctx context.Context, id int64) (ModelService, error) {
	svc, _, err := s.getServiceWithSecret(ctx, id)
	return svc, err
}

func (s *Service) validateModelReadyForNode(ctx context.Context, modelKey string, nodeID int64) (ModelSpec, error) {
	spec, ok := FindModelSpec(modelKey)
	if !ok || !IsLocalModel(modelKey) || modelKey == ModelOpenCV {
		return ModelSpec{}, newError(ErrInvalid, "仅支持部署本地 AI 视觉模型为常驻服务（%s 按需在算力节点运行，无需部署常驻服务）", modelKey)
	}
	platformReady, _ := probeWeights(s.modelsDir(), spec)
	var capsRaw []byte
	nodeHasWeights := false
	err := s.db.QueryRow(ctx, "SELECT capabilities FROM prelabel_node_capabilities WHERE node_id = $1", nodeID).Scan(&capsRaw)
	if err == nil && len(capsRaw) > 0 {
		var caps map[string]NodeModelCapability
		if json.Unmarshal(capsRaw, &caps) == nil {
			if ci, exists := caps[modelKey]; exists {
				nodeHasWeights = ci.WeightsReady
				if !ci.RuntimeReady {
					msg := fmt.Sprintf("目标训练节点缺少 %s 所需的运行环境", spec.Name)
					if ci.Reason != "" {
						msg += "：" + ci.Reason
					}
					return ModelSpec{}, &Error{Kind: ErrInvalid, Message: msg}
				}
			}
		}
	}
	if !platformReady && !nodeHasWeights {
		return ModelSpec{}, newError(ErrInvalid, "模型「%s」权重尚未下载或上传，请先在「模型与权重」页面完成下载或上传后再部署服务", spec.Name)
	}
	return spec, nil
}

func (s *Service) validateNodeAndDevice(ctx context.Context, nodeID int64, rawDevice string) (string, int, int, error) {
	var (
		hwRaw      []byte
		pMin, pMax int
	)
	err := s.db.QueryRow(ctx, `SELECT n.hardware, coalesce(c.serve_port_min, $2), coalesce(c.serve_port_max, $3)
		FROM compute_nodes n
		LEFT JOIN prelabel_node_capabilities c ON c.node_id = n.id
		WHERE n.id = $1`, nodeID, defaultServePortMin, defaultServePortMax).Scan(&hwRaw, &pMin, &pMax)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", 0, 0, &Error{Kind: ErrNotFound, Message: "所选训练节点不存在"}
	}
	if err != nil {
		return "", 0, 0, err
	}
	var hw nodeHardwareSnapshot
	_ = json.Unmarshal(hwRaw, &hw)

	device := strings.TrimSpace(rawDevice)
	if device == "" {
		if len(hw.GPUs) > 0 {
			idx := int64(0)
			if hw.GPUs[0].Index != nil {
				idx = *hw.GPUs[0].Index
			}
			device = fmt.Sprintf("cuda:%d", idx)
		} else {
			device = "cpu"
		}
	}
	norm, err := normalizeServeDevice(device)
	if err != nil {
		return "", 0, 0, err
	}
	if idx, ok := parseCUDAIndex(norm); ok {
		if len(hw.GPUs) == 0 {
			return "", 0, 0, &Error{Kind: ErrInvalid, Message: "该训练节点未检测到可用 NVIDIA GPU，请选择 CPU 运行"}
		}
		found := false
		for i, g := range hw.GPUs {
			gIdx := int64(i)
			if g.Index != nil {
				gIdx = *g.Index
			}
			if gIdx == int64(idx) {
				found = true
				break
			}
		}
		if !found {
			return "", 0, 0, newError(ErrInvalid, "该训练节点不存在显卡 %s", norm)
		}
	}
	if pMin < 1024 || pMin > 65535 {
		pMin = defaultServePortMin
	}
	if pMax < pMin || pMax > 65535 {
		pMax = defaultServePortMax
	}
	return norm, pMin, pMax, nil
}

// CreateService creates (and optionally starts) a persistent prelabel model service on a chosen node & GPU/CPU.
func (s *Service) CreateService(ctx context.Context, in CreateServiceInput) (ModelService, error) {
	if in.NodeID <= 0 {
		return ModelService{}, &Error{Kind: ErrInvalid, Message: "请选择部署目标训练节点"}
	}
	spec, err := s.validateModelReadyForNode(ctx, strings.TrimSpace(in.Model), in.NodeID)
	if err != nil {
		return ModelService{}, err
	}
	device, pMin, pMax, err := s.validateNodeAndDevice(ctx, in.NodeID, in.Device)
	if err != nil {
		return ModelService{}, err
	}

	port := in.Port
	if port == 0 {
		rows, err := s.db.Query(ctx, "SELECT port FROM prelabel_services WHERE node_id = $1", in.NodeID)
		if err != nil {
			return ModelService{}, err
		}
		used := []int{}
		for rows.Next() {
			var p int
			if rows.Scan(&p) == nil {
				used = append(used, p)
			}
		}
		rows.Close()
		port = pickFreePort(pMin, pMax, used)
	}
	if port < 1024 || port > 65535 {
		return ModelService{}, &Error{Kind: ErrInvalid, Message: "开放端口必须在 1024–65535 之间"}
	}

	name := strings.TrimSpace(in.Name)
	if name == "" {
		name = fmt.Sprintf("%s · %s :%d", spec.Key, device, port)
	}
	if utf8.RuneCountInString(name) > maxServiceNameRunes {
		return ModelService{}, newError(ErrInvalid, "服务名称不能超过 %d 个字符", maxServiceNameRunes)
	}

	if in.IdleTimeoutMinutes < 0 || in.IdleTimeoutMinutes > 10080 {
		return ModelService{}, &Error{Kind: ErrInvalid, Message: "空闲自动停止时长必须在 0–10080 分钟之间"}
	}

	autoStart := true
	if in.AutoStart != nil {
		autoStart = *in.AutoStart
	}
	startNow := true
	if in.StartImmediately != nil {
		startNow = *in.StartImmediately
	}
	desired := ServiceDesiredRunning
	status := ServiceStatusStarting
	if !startNow {
		desired = ServiceDesiredStopped
		status = ServiceStatusStopped
	}

	params := map[string]any{}
	for k, v := range spec.DefaultParams {
		params[k] = v
	}
	for k, v := range in.DefaultParams {
		params[k] = v
	}

	var okDatasetID *int64
	if in.OKDatasetID != nil && *in.OKDatasetID > 0 {
		var exists bool
		if err := s.db.QueryRow(ctx, "SELECT EXISTS(SELECT 1 FROM datasets WHERE id = $1 AND deleted_at IS NULL)", *in.OKDatasetID).Scan(&exists); err != nil {
			return ModelService{}, err
		}
		if !exists {
			return ModelService{}, &Error{Kind: ErrInvalid, Message: "所选 OK 正样本数据集不存在"}
		}
		id := *in.OKDatasetID
		okDatasetID = &id
	}
	okImgIDs := in.OKImageIDs
	if okImgIDs == nil {
		okImgIDs = []int64{}
	}

	apiKey := strings.TrimSpace(in.APIKey)
	if in.AuthEnabled && apiKey == "" {
		apiKey = generateServiceAPIKey()
	}

	var id int64
	err = s.db.QueryRow(ctx, `INSERT INTO prelabel_services (
			name, model, node_id, device, port, desired_state, status, auto_start, idle_timeout_minutes,
			default_params, ok_dataset_id, ok_image_ids, auth_enabled, api_key
		) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14) RETURNING id`,
		name, spec.Key, in.NodeID, device, port, desired, status, autoStart, in.IdleTimeoutMinutes,
		params, okDatasetID, okImgIDs, in.AuthEnabled, apiKey).Scan(&id)
	if err != nil {
		var pgErr *pgconn.PgError
		if errors.As(err, &pgErr) && pgErr.Code == "23505" {
			return ModelService{}, newError(ErrConflict, "该训练节点的端口 %d 已被其他预标注模型服务占用", port)
		}
		return ModelService{}, err
	}

	s.notifyNodeServices(in.NodeID)
	svc, _, err := s.getServiceWithSecret(ctx, id)
	return svc, err
}

// UpdateService updates service parameters, GPU device, port, OK binding, auth or lifecycle options.
func (s *Service) UpdateService(ctx context.Context, id int64, in UpdateServiceInput) (ModelService, error) {
	cur, curKey, err := s.getServiceWithSecret(ctx, id)
	if err != nil {
		return ModelService{}, err
	}

	name := cur.Name
	if in.Name != nil {
		name = strings.TrimSpace(*in.Name)
		if name == "" || utf8.RuneCountInString(name) > maxServiceNameRunes {
			return ModelService{}, newError(ErrInvalid, "服务名称不能为空且不能超过 %d 个字符", maxServiceNameRunes)
		}
	}

	device := cur.Device
	if in.Device != nil {
		norm, _, _, verr := s.validateNodeAndDevice(ctx, cur.NodeID, *in.Device)
		if verr != nil {
			return ModelService{}, verr
		}
		device = norm
	}

	port := cur.Port
	if in.Port != nil {
		if *in.Port < 1024 || *in.Port > 65535 {
			return ModelService{}, &Error{Kind: ErrInvalid, Message: "开放端口必须在 1024–65535 之间"}
		}
		port = *in.Port
	}

	autoStart := cur.AutoStart
	if in.AutoStart != nil {
		autoStart = *in.AutoStart
	}

	idleTimeout := cur.IdleTimeoutMinutes
	if in.IdleTimeoutMinutes != nil {
		if *in.IdleTimeoutMinutes < 0 || *in.IdleTimeoutMinutes > 10080 {
			return ModelService{}, &Error{Kind: ErrInvalid, Message: "空闲自动停止时长必须在 0–10080 分钟之间"}
		}
		idleTimeout = *in.IdleTimeoutMinutes
	}

	params := cur.DefaultParams
	if in.DefaultParams != nil {
		params = map[string]any{}
		if spec, ok := FindModelSpec(cur.Model); ok {
			for k, v := range spec.DefaultParams {
				params[k] = v
			}
		}
		for k, v := range *in.DefaultParams {
			params[k] = v
		}
	}

	okDatasetID := cur.OKDatasetID
	if in.OKDatasetID != nil {
		if *in.OKDatasetID <= 0 {
			okDatasetID = nil
		} else {
			var exists bool
			if err := s.db.QueryRow(ctx, "SELECT EXISTS(SELECT 1 FROM datasets WHERE id = $1 AND deleted_at IS NULL)", *in.OKDatasetID).Scan(&exists); err != nil {
				return ModelService{}, err
			}
			if !exists {
				return ModelService{}, &Error{Kind: ErrInvalid, Message: "所选 OK 正样本数据集不存在"}
			}
			did := *in.OKDatasetID
			okDatasetID = &did
		}
	}

	okImgIDs := cur.OKImageIDs
	if in.OKImageIDs != nil {
		okImgIDs = *in.OKImageIDs
		if okImgIDs == nil {
			okImgIDs = []int64{}
		}
	}

	authEnabled := cur.AuthEnabled
	if in.AuthEnabled != nil {
		authEnabled = *in.AuthEnabled
	}
	apiKey := curKey
	if in.APIKey != nil {
		apiKey = strings.TrimSpace(*in.APIKey)
	}
	if authEnabled && apiKey == "" {
		apiKey = generateServiceAPIKey()
	}

	nextStatus := cur.Status
	if cur.DesiredState == ServiceDesiredRunning {
		nextStatus = ServiceStatusStarting
	}

	_, err = s.db.Exec(ctx, `UPDATE prelabel_services
		SET name = $2, device = $3, port = $4, auto_start = $5, idle_timeout_minutes = $6,
			default_params = $7, ok_dataset_id = $8, ok_image_ids = $9,
			auth_enabled = $10, api_key = $11, status = $12,
			error = '', error_detail = '', config_version = config_version + 1, updated_at = now()
		WHERE id = $1`,
		id, name, device, port, autoStart, idleTimeout, params, okDatasetID, okImgIDs, authEnabled, apiKey, nextStatus)
	if err != nil {
		var pgErr *pgconn.PgError
		if errors.As(err, &pgErr) && pgErr.Code == "23505" {
			return ModelService{}, newError(ErrConflict, "该训练节点的端口 %d 已被其他预标注模型服务占用", port)
		}
		return ModelService{}, err
	}

	s.notifyNodeServices(cur.NodeID)
	return s.GetService(ctx, id)
}

// StartService sets desired_state='running' and wakes the owning node.
func (s *Service) StartService(ctx context.Context, id int64) (ModelService, error) {
	cur, err := s.GetService(ctx, id)
	if err != nil {
		return ModelService{}, err
	}
	if _, err := s.validateModelReadyForNode(ctx, cur.Model, cur.NodeID); err != nil {
		return ModelService{}, err
	}
	_, err = s.db.Exec(ctx, `UPDATE prelabel_services
		SET desired_state = 'running', status = 'starting', error = '', error_detail = '',
			restart_count = 0, config_version = config_version + 1, updated_at = now()
		WHERE id = $1`, id)
	if err != nil {
		return ModelService{}, err
	}
	s.notifyNodeServices(cur.NodeID)
	return s.GetService(ctx, id)
}

// StopService sets desired_state='stopped' and wakes the owning node to stop the HTTP server and free VRAM.
func (s *Service) StopService(ctx context.Context, id int64) (ModelService, error) {
	cur, err := s.GetService(ctx, id)
	if err != nil {
		return ModelService{}, err
	}
	nextStatus := ServiceStatusStopping
	if !cur.NodeOnline || cur.Status == ServiceStatusStopped || cur.Status == ServiceStatusFailed {
		nextStatus = ServiceStatusStopped
	}
	_, err = s.db.Exec(ctx, `UPDATE prelabel_services
		SET desired_state = 'stopped', status = $2, error = '', error_detail = '',
			stopped_at = CASE WHEN $2 = 'stopped' THEN now() ELSE stopped_at END, updated_at = now()
		WHERE id = $1`, id, nextStatus)
	if err != nil {
		return ModelService{}, err
	}
	s.notifyNodeServices(cur.NodeID)
	return s.GetService(ctx, id)
}

// RestartService forces the owning node to reload the model and rebind the port.
func (s *Service) RestartService(ctx context.Context, id int64) (ModelService, error) {
	return s.StartService(ctx, id)
}

// RotateServiceAPIKey generates a new API key, enables auth, and returns the plaintext key once.
func (s *Service) RotateServiceAPIKey(ctx context.Context, id int64) (ModelService, error) {
	cur, err := s.GetService(ctx, id)
	if err != nil {
		return ModelService{}, err
	}
	newKey := generateServiceAPIKey()
	_, err = s.db.Exec(ctx, `UPDATE prelabel_services
		SET auth_enabled = true, api_key = $2, config_version = config_version + 1, updated_at = now()
		WHERE id = $1`, id, newKey)
	if err != nil {
		return ModelService{}, err
	}
	s.notifyNodeServices(cur.NodeID)
	svc, _, err := s.getServiceWithSecret(ctx, id)
	return svc, err
}

// DeleteService removes a service record and wakes the owning node to tear down any running instance.
func (s *Service) DeleteService(ctx context.Context, id int64) error {
	var nodeID int64
	err := s.db.QueryRow(ctx, "DELETE FROM prelabel_services WHERE id = $1 RETURNING node_id", id).Scan(&nodeID)
	if errors.Is(err, pgx.ErrNoRows) {
		return &Error{Kind: ErrNotFound, Message: "预标注模型服务不存在"}
	}
	if err != nil {
		return err
	}
	s.notifyNodeServices(nodeID)
	return nil
}

// ---- Agent desired-state reconciliation ----

// GetNodeDesiredServices returns all configured services for nodeID so the trainer's
// PrelabelServeManager can reconcile running processes against desired state.
// When boot is true (initial call right after trainer startup), services with auto_start=false
// are cleanly marked stopped instead of auto-restored.
func (s *Service) GetNodeDesiredServices(ctx context.Context, nodeID int64, boot bool) ([]DesiredServiceSpec, error) {
	if boot {
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_services
			SET desired_state = 'stopped', status = 'stopped', stopped_at = now(), updated_at = now()
			WHERE node_id = $1 AND desired_state = 'running' AND auto_start = false`, nodeID)
	}

	rows, err := s.db.Query(ctx, `SELECT id, name, model, device, port, desired_state, auto_start,
			idle_timeout_minutes, default_params, ok_dataset_id, ok_image_ids,
			auth_enabled, api_key, config_version
		FROM prelabel_services
		WHERE node_id = $1
		ORDER BY id`, nodeID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	type rowItem struct {
		spec        DesiredServiceSpec
		okDatasetID *int64
		okImageIDs  []int64
	}
	list := []rowItem{}
	for rows.Next() {
		var r rowItem
		if err := rows.Scan(&r.spec.ID, &r.spec.Name, &r.spec.Model, &r.spec.Device, &r.spec.Port,
			&r.spec.DesiredState, &r.spec.AutoStart, &r.spec.IdleTimeoutMinutes,
			&r.spec.DefaultParams, &r.okDatasetID, &r.okImageIDs,
			&r.spec.AuthEnabled, &r.spec.APIKey, &r.spec.ConfigVersion); err != nil {
			return nil, err
		}
		if r.spec.DefaultParams == nil {
			r.spec.DefaultParams = map[string]any{}
		}
		r.spec.WeightsURL = fmt.Sprintf("/api/v1/compute/agent/prelabel/weights/%s", r.spec.Model)
		list = append(list, r)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	out := make([]DesiredServiceSpec, 0, len(list))
	for _, item := range list {
		if item.spec.DesiredState == ServiceDesiredRunning {
			if len(item.okImageIDs) > 0 {
				item.spec.OKImages = s.loadServiceOKImagesByIDs(ctx, item.okImageIDs)
			} else if item.okDatasetID != nil && *item.okDatasetID > 0 {
				item.spec.OKImages = s.loadServiceOKImagesByDataset(ctx, *item.okDatasetID)
			}
		}
		out = append(out, item.spec)
	}
	return out, nil
}

func (s *Service) loadServiceOKImagesByIDs(ctx context.Context, imageIDs []int64) []StepTaskImage {
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, rel_path, width, height FROM dataset_images WHERE id = ANY($1) ORDER BY id`, imageIDs)
	if err != nil {
		return nil
	}
	defer rows.Close()
	out := []StepTaskImage{}
	for rows.Next() {
		var iid, did int64
		var rel string
		var w, h *int
		if rows.Scan(&iid, &did, &rel, &w, &h) == nil {
			out = append(out, StepTaskImage{
				ID: iid, DatasetID: did, ImageID: iid, RelPath: rel, FileName: filepath.Base(rel),
				Role: RoleOKSample, Width: w, Height: h,
				URL: fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", did, iid),
			})
		}
	}
	return out
}

func (s *Service) loadServiceOKImagesByDataset(ctx context.Context, datasetID int64) []StepTaskImage {
	rows, err := s.db.Query(ctx, `SELECT id, dataset_id, rel_path, width, height FROM dataset_images WHERE dataset_id = $1 ORDER BY id LIMIT 200`, datasetID)
	if err != nil {
		return nil
	}
	defer rows.Close()
	out := []StepTaskImage{}
	for rows.Next() {
		var iid, did int64
		var rel string
		var w, h *int
		if rows.Scan(&iid, &did, &rel, &w, &h) == nil {
			out = append(out, StepTaskImage{
				ID: iid, DatasetID: did, ImageID: iid, RelPath: rel, FileName: filepath.Base(rel),
				Role: RoleOKSample, Width: w, Height: h,
				URL: fmt.Sprintf("/api/v1/compute/agent/prelabel/dataset-images/%d/%d/file", did, iid),
			})
		}
	}
	return out
}

var validServiceStatuses = []string{
	ServiceStatusStopped,
	ServiceStatusStarting,
	ServiceStatusSyncingWeights,
	ServiceStatusLoading,
	ServiceStatusRunning,
	ServiceStatusStopping,
	ServiceStatusFailed,
}

// ReportNodeServicesStatus updates live runtime telemetry reported by a training node.
func (s *Service) ReportNodeServicesStatus(ctx context.Context, nodeID int64, batch AgentServiceStatusBatch) error {
	if batch.ServeHost != "" || (batch.ServePortMin >= 1024 && batch.ServePortMax >= batch.ServePortMin) {
		pMin, pMax := batch.ServePortMin, batch.ServePortMax
		if pMin < 1024 || pMin > 65535 {
			pMin = defaultServePortMin
		}
		if pMax < pMin || pMax > 65535 {
			pMax = defaultServePortMax
		}
		_, _ = s.db.Exec(ctx, `INSERT INTO prelabel_node_capabilities (node_id, serve_host, serve_port_min, serve_port_max, reported_at)
			VALUES ($1, $2, $3, $4, now())
			ON CONFLICT (node_id) DO UPDATE
			SET serve_host = CASE WHEN EXCLUDED.serve_host <> '' THEN EXCLUDED.serve_host ELSE prelabel_node_capabilities.serve_host END,
				serve_port_min = EXCLUDED.serve_port_min,
				serve_port_max = EXCLUDED.serve_port_max`,
			nodeID, strings.TrimSpace(batch.ServeHost), pMin, pMax)
	}

	for _, rep := range batch.Services {
		st := strings.TrimSpace(rep.Status)
		if !slices.Contains(validServiceStatuses, st) {
			continue
		}
		errMsg := truncateString(strings.TrimSpace(rep.Error), maxErrorRunes)
		errDetail := truncateString(strings.TrimSpace(rep.ErrorDetail), maxErrorDetailRunes)
		logTail := truncateString(strings.TrimSpace(rep.LogTail), maxServiceLogRunes)

		if rep.IdleStopped {
			_, _ = s.db.Exec(ctx, `UPDATE prelabel_services
				SET desired_state = 'stopped', status = 'stopped',
					actual_device = CASE WHEN $3 <> '' THEN $3 ELSE actual_device END,
					advertised_host = CASE WHEN $4 <> '' THEN $4 ELSE advertised_host END,
					memory_bank_size = $5, requests_total = $6, avg_latency_ms = $7,
					last_request_at = coalesce($8, last_request_at),
					restart_count = $9, error = $10, error_detail = $11, log_tail = $12,
					stopped_at = now(), last_heartbeat_at = now(), updated_at = now()
				WHERE id = $1 AND node_id = $2 AND config_version = $13`,
				rep.ID, nodeID, rep.ActualDevice, strings.TrimSpace(rep.AdvertisedHost),
				rep.MemoryBankSize, rep.RequestsTotal, rep.AvgLatencyMS, rep.LastRequestAt,
				rep.RestartCount, errMsg, errDetail, logTail, rep.ConfigVersion)
			continue
		}

		// Only apply status if the node is reporting against the current config_version (avoids stale reports overriding fresh user actions).
		_, _ = s.db.Exec(ctx, `UPDATE prelabel_services
			SET status = $3,
				actual_device = CASE WHEN $4 <> '' THEN $4 ELSE actual_device END,
				advertised_host = CASE WHEN $5 <> '' THEN $5 ELSE advertised_host END,
				memory_bank_size = $6,
				requests_total = $7,
				avg_latency_ms = $8,
				last_request_at = coalesce($9, last_request_at),
				restart_count = $10,
				error = $11,
				error_detail = $12,
				log_tail = CASE WHEN $13 <> '' THEN $13 ELSE log_tail END,
				started_at = CASE WHEN $3 = 'running' THEN coalesce(started_at, now()) ELSE started_at END,
				stopped_at = CASE WHEN $3 IN ('stopped', 'failed') THEN now() ELSE NULL END,
				last_heartbeat_at = now(),
				updated_at = now()
			WHERE id = $1 AND node_id = $2 AND ($14 = 0 OR config_version = $14)`,
			rep.ID, nodeID, st, rep.ActualDevice, strings.TrimSpace(rep.AdvertisedHost),
			rep.MemoryBankSize, rep.RequestsTotal, rep.AvgLatencyMS, rep.LastRequestAt,
			rep.RestartCount, errMsg, errDetail, logTail, rep.ConfigVersion)
	}
	return nil
}

// findMatchingRunningService finds an online running service matching modelKey (and optionally okDatasetID).
func (s *Service) findMatchingRunningService(ctx context.Context, modelKey string, okDatasetID int64) (*ModelService, string, error) {
	rows, err := s.db.Query(ctx, serviceSelectSQL+`
		WHERE s.model = $1 AND s.status = 'running' AND s.desired_state = 'running'
			AND n.last_seen_at >= now() - interval '2 minutes'
		ORDER BY (CASE WHEN $2 > 0 AND s.ok_dataset_id = $2 THEN 0 ELSE 1 END), s.requests_total ASC, s.id ASC`,
		modelKey, okDatasetID)
	if err != nil {
		return nil, "", err
	}
	defer rows.Close()
	if rows.Next() {
		svc, key, err := s.scanModelService(rows, true)
		if err != nil {
			return nil, "", err
		}
		return &svc, key, nil
	}
	return nil, "", nil
}

// serviceInternalBaseURL computes the HTTP URL the Go server uses to talk to the trainer's open port.
func serviceInternalBaseURL(svc ModelService) (string, error) {
	host := strings.TrimSpace(svc.NodeAddress)
	if host == "" {
		host = strings.TrimSpace(svc.AdvertisedHost)
	}
	if host == "" {
		return "", &Error{Kind: ErrConflict, Message: "目标训练节点尚无可达网络地址"}
	}
	return "http://" + net.JoinHostPort(host, strconv.Itoa(svc.Port)), nil
}
