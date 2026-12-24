package prelabel

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/jackc/pgx/v5"
)

const (
	maxWeightUploadBytes = 16 << 30 // 16 GiB (LocateAnything-3B is ~7.3GB)
	maxWeightChunkBytes  = 64 << 20 // 64 MiB per chunk
	weightDiskReserve    = 512 << 20
)

func (s *Service) modelsDir() string {
	return filepath.Join(s.storage.Dir("prelabel"), "models")
}

func (s *Service) tmpDir() string {
	return filepath.Join(s.storage.Dir("prelabel"), "tmp")
}

func (s *Service) weightUploadPath(uploadID int64) string {
	return filepath.Join(s.tmpDir(), fmt.Sprintf("weight-upload-%d.part", uploadID))
}

// validateWeightTarget ensures targetPath matches one of the allowed weight paths of model.
func validateWeightTarget(modelKey, targetPath string) (WeightFileSpec, error) {
	spec, ok := FindModelSpec(modelKey)
	if !ok || !IsLocalModel(modelKey) || len(spec.Weights) == 0 {
		return WeightFileSpec{}, &Error{Kind: ErrInvalid, Message: "该模型不需要本地权重文件"}
	}
	clean := path.Clean("/" + strings.TrimSpace(targetPath))
	clean = strings.TrimPrefix(clean, "/")
	for _, w := range spec.Weights {
		if w.Path == clean {
			return w, nil
		}
		for _, alt := range w.Alternatives {
			if alt == clean {
				cp := w
				cp.Path = clean
				lowerAlt := strings.ToLower(clean)
				if strings.HasSuffix(lowerAlt, ".pth") || strings.HasSuffix(lowerAlt, ".pt") || strings.HasSuffix(lowerAlt, ".safetensors") || strings.HasSuffix(lowerAlt, ".bin") {
					cp.IsDir = false
				}
				return cp, nil
			}
		}
	}
	return WeightFileSpec{}, newError(ErrInvalid, "权重目标路径 %q 不属于模型 %s 的规定目录结构", targetPath, modelKey)
}

// StartWeightUpload starts a chunked browser upload for a model weight file or archive.
func (s *Service) StartWeightUpload(ctx context.Context, modelKey string, in StartWeightUploadInput) (WeightUpload, error) {
	wspec, err := validateWeightTarget(modelKey, in.TargetPath)
	if err != nil {
		return WeightUpload{}, err
	}
	fileName := strings.TrimSpace(in.FileName)
	if fileName == "" || len(fileName) > 255 {
		return WeightUpload{}, &Error{Kind: ErrInvalid, Message: "文件名不能为空且不能超过 255 个字符"}
	}
	if in.FileSize <= 0 || in.FileSize > maxWeightUploadBytes {
		return WeightUpload{}, &Error{Kind: ErrInvalid, Message: "权重文件大小超出允许范围（1 B – 16 GiB）"}
	}
	isArchive := in.IsArchive || wspec.IsDir
	if wspec.IsDir {
		lower := strings.ToLower(fileName)
		if !strings.HasSuffix(lower, ".zip") && !strings.HasSuffix(lower, ".tar.gz") && !strings.HasSuffix(lower, ".tgz") && !strings.HasSuffix(lower, ".tar") {
			return WeightUpload{}, &Error{Kind: ErrInvalid, Message: "目录型权重（如 bert-base-uncased / locateanything）请打包为 .zip 或 .tar.gz 后上传"}
		}
	}
	if err := s.checkDiskSpace(in.FileSize + weightDiskReserve); err != nil {
		return WeightUpload{}, err
	}
	if err := os.MkdirAll(s.tmpDir(), 0o755); err != nil {
		return WeightUpload{}, err
	}
	var up WeightUpload
	err = s.db.QueryRow(ctx, `INSERT INTO prelabel_weight_uploads
		(model, target_path, file_name, file_size, is_archive, status)
		VALUES ($1, $2, $3, $4, $5, 'uploading')
		RETURNING id, model, target_path, file_name, file_size, received_bytes, is_archive, status, error, created_at, updated_at`,
		modelKey, wspec.Path, fileName, in.FileSize, isArchive).Scan(
		&up.ID, &up.Model, &up.TargetPath, &up.FileName, &up.FileSize,
		&up.ReceivedBytes, &up.IsArchive, &up.Status, &up.Error, &up.CreatedAt, &up.UpdatedAt)
	if err != nil {
		return WeightUpload{}, err
	}
	// Create empty staging file.
	if f, err := os.OpenFile(s.weightUploadPath(up.ID), os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644); err == nil {
		_ = f.Close()
	}
	up.CreatedAt, up.UpdatedAt = up.CreatedAt.UTC(), up.UpdatedAt.UTC()
	return up, nil
}

// GetWeightUpload returns the state of one chunked weight upload.
func (s *Service) GetWeightUpload(ctx context.Context, modelKey string, uploadID int64) (WeightUpload, error) {
	var up WeightUpload
	err := s.db.QueryRow(ctx, `SELECT id, model, target_path, file_name, file_size, received_bytes, is_archive, status, error, created_at, updated_at
		FROM prelabel_weight_uploads WHERE id = $1 AND model = $2`, uploadID, modelKey).Scan(
		&up.ID, &up.Model, &up.TargetPath, &up.FileName, &up.FileSize,
		&up.ReceivedBytes, &up.IsArchive, &up.Status, &up.Error, &up.CreatedAt, &up.UpdatedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return WeightUpload{}, &Error{Kind: ErrNotFound, Message: "权重上传记录不存在"}
	}
	if err != nil {
		return WeightUpload{}, err
	}
	up.CreatedAt, up.UpdatedAt = up.CreatedAt.UTC(), up.UpdatedAt.UTC()
	return up, nil
}

// AppendWeightChunk appends a sequential chunk at offset to an active weight upload.
func (s *Service) AppendWeightChunk(ctx context.Context, modelKey string, uploadID, offset int64, r io.Reader) (WeightUpload, error) {
	up, err := s.GetWeightUpload(ctx, modelKey, uploadID)
	if err != nil {
		return WeightUpload{}, err
	}
	if up.Status != "uploading" {
		return WeightUpload{}, &Error{Kind: ErrConflict, Message: "该上传任务已结束，不能继续写入分块"}
	}
	if offset != up.ReceivedBytes {
		return WeightUpload{}, newError(ErrUploadOffsetMismatch, "分块偏移量不一致：期望 %d，收到 %d", up.ReceivedBytes, offset)
	}
	partPath := s.weightUploadPath(uploadID)
	f, err := os.OpenFile(partPath, os.O_WRONLY, 0o644)
	if err != nil {
		return WeightUpload{}, &Error{Kind: ErrConflict, Message: "上传临时文件已丢失，请取消后重新上传"}
	}
	defer f.Close()
	if _, err := f.Seek(offset, io.SeekStart); err != nil {
		return WeightUpload{}, err
	}
	n, err := io.Copy(f, io.LimitReader(r, maxWeightChunkBytes+1))
	if err != nil {
		return WeightUpload{}, err
	}
	if n > maxWeightChunkBytes {
		_ = f.Truncate(offset)
		return WeightUpload{}, &Error{Kind: ErrBadRequest, Message: "单个分块不能超过 64 MiB"}
	}
	newTotal := offset + n
	if newTotal > up.FileSize {
		_ = f.Truncate(offset)
		return WeightUpload{}, &Error{Kind: ErrBadRequest, Message: "写入字节数超出声明的文件大小"}
	}
	err = s.db.QueryRow(ctx, `UPDATE prelabel_weight_uploads SET received_bytes = $3, updated_at = now()
		WHERE id = $1 AND model = $2 AND status = 'uploading'
		RETURNING id, model, target_path, file_name, file_size, received_bytes, is_archive, status, error, created_at, updated_at`,
		uploadID, modelKey, newTotal).Scan(
		&up.ID, &up.Model, &up.TargetPath, &up.FileName, &up.FileSize,
		&up.ReceivedBytes, &up.IsArchive, &up.Status, &up.Error, &up.CreatedAt, &up.UpdatedAt)
	if err != nil {
		return WeightUpload{}, err
	}
	up.CreatedAt, up.UpdatedAt = up.CreatedAt.UTC(), up.UpdatedAt.UTC()
	return up, nil
}

// CommitWeightUpload atomically places an uploaded weight file or extracts an archive into /data/prelabel/models/.
func (s *Service) CommitWeightUpload(ctx context.Context, modelKey string, uploadID int64) (WeightUpload, error) {
	up, err := s.GetWeightUpload(ctx, modelKey, uploadID)
	if err != nil {
		return WeightUpload{}, err
	}
	if up.Status == "completed" {
		return up, nil
	}
	if up.Status != "uploading" {
		return WeightUpload{}, &Error{Kind: ErrConflict, Message: "该上传任务已结束"}
	}
	if up.ReceivedBytes != up.FileSize {
		return WeightUpload{}, newError(ErrConflict, "权重尚未上传完成（已接收 %d / %d 字节）", up.ReceivedBytes, up.FileSize)
	}
	partPath := s.weightUploadPath(uploadID)
	if _, err := os.Stat(partPath); err != nil {
		return WeightUpload{}, &Error{Kind: ErrConflict, Message: "上传临时文件已丢失，请重新上传"}
	}
	if err := os.MkdirAll(s.modelsDir(), 0o755); err != nil {
		return WeightUpload{}, err
	}
	dest := filepath.Join(s.modelsDir(), filepath.FromSlash(up.TargetPath))
	if up.IsArchive {
		if err := extractWeightArchive(partPath, up.FileName, dest); err != nil {
			_, _ = s.db.Exec(ctx, "UPDATE prelabel_weight_uploads SET status = 'failed', error = $2, updated_at = now() WHERE id = $1", uploadID, err.Error())
			_ = os.Remove(partPath)
			return WeightUpload{}, &Error{Kind: ErrInvalid, Message: "解压权重压缩包失败：" + err.Error()}
		}
		_ = os.Remove(partPath)
	} else {
		if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
			return WeightUpload{}, err
		}
		if err := os.Rename(partPath, dest); err != nil {
			if err := copyFileAtomic(partPath, dest); err != nil {
				return WeightUpload{}, err
			}
			_ = os.Remove(partPath)
		}
	}

	err = s.db.QueryRow(ctx, `UPDATE prelabel_weight_uploads SET status = 'completed', updated_at = now()
		WHERE id = $1 RETURNING id, model, target_path, file_name, file_size, received_bytes, is_archive, status, error, created_at, updated_at`,
		uploadID).Scan(
		&up.ID, &up.Model, &up.TargetPath, &up.FileName, &up.FileSize,
		&up.ReceivedBytes, &up.IsArchive, &up.Status, &up.Error, &up.CreatedAt, &up.UpdatedAt)
	if err != nil {
		return WeightUpload{}, err
	}
	up.CreatedAt, up.UpdatedAt = up.CreatedAt.UTC(), up.UpdatedAt.UTC()
	return up, nil
}

// CancelWeightUpload cancels an active upload and deletes its temporary file.
func (s *Service) CancelWeightUpload(ctx context.Context, modelKey string, uploadID int64) (WeightUpload, error) {
	up, err := s.GetWeightUpload(ctx, modelKey, uploadID)
	if err != nil {
		return WeightUpload{}, err
	}
	if up.Status != "uploading" {
		return up, nil
	}
	_ = os.Remove(s.weightUploadPath(uploadID))
	err = s.db.QueryRow(ctx, `UPDATE prelabel_weight_uploads SET status = 'canceled', updated_at = now()
		WHERE id = $1 RETURNING id, model, target_path, file_name, file_size, received_bytes, is_archive, status, error, created_at, updated_at`,
		uploadID).Scan(
		&up.ID, &up.Model, &up.TargetPath, &up.FileName, &up.FileSize,
		&up.ReceivedBytes, &up.IsArchive, &up.Status, &up.Error, &up.CreatedAt, &up.UpdatedAt)
	if err != nil {
		return WeightUpload{}, err
	}
	up.CreatedAt, up.UpdatedAt = up.CreatedAt.UTC(), up.UpdatedAt.UTC()
	return up, nil
}

// DeleteModelWeights removes all weight files for a local model from /data/prelabel/models/.
func (s *Service) DeleteModelWeights(_ context.Context, modelKey string) error {
	spec, ok := FindModelSpec(modelKey)
	if !ok || !IsLocalModel(modelKey) || len(spec.Weights) == 0 {
		return &Error{Kind: ErrNotFound, Message: "模型不存在或没有本地权重"}
	}
	for _, w := range spec.Weights {
		for _, rel := range append([]string{w.Path}, w.Alternatives...) {
			full := filepath.Join(s.modelsDir(), filepath.FromSlash(rel))
			if err := os.RemoveAll(full); err != nil && !os.IsNotExist(err) {
				return err
			}
		}
	}
	return nil
}

// StartWeightDownload queues a weight download job (claimed by an online training node with internet/mirror access).
func (s *Service) StartWeightDownload(ctx context.Context, modelKey, source string) (WeightDownload, error) {
	spec, ok := FindModelSpec(modelKey)
	if !ok || !IsLocalModel(modelKey) || len(spec.Weights) == 0 {
		return WeightDownload{}, &Error{Kind: ErrInvalid, Message: "该模型不需要下载权重文件"}
	}
	source = strings.TrimSpace(source)
	if source == "" {
		source = "auto"
	}
	if source != "auto" && source != "mirror" && source != "official" && source != "modelscope" {
		return WeightDownload{}, &Error{Kind: ErrInvalid, Message: "下载源只能是 auto、mirror、official 或 modelscope"}
	}
	var existingID int64
	err := s.db.QueryRow(ctx, `SELECT id FROM prelabel_weight_downloads WHERE model = $1 AND status IN ('queued', 'running') ORDER BY id DESC LIMIT 1`, modelKey).Scan(&existingID)
	if err == nil {
		return s.GetWeightDownload(ctx, modelKey, existingID)
	}
	if !errors.Is(err, pgx.ErrNoRows) {
		return WeightDownload{}, err
	}

	var id int64
	err = s.db.QueryRow(ctx, `INSERT INTO prelabel_weight_downloads (model, source, status, message)
		VALUES ($1, $2, 'queued', '等待训练节点领取权重下载任务') RETURNING id`, modelKey, source).Scan(&id)
	if err != nil {
		return WeightDownload{}, err
	}
	if s.models != nil {
		s.models.NotifyTasks()
	}
	return s.GetWeightDownload(ctx, modelKey, id)
}

// GetWeightDownload returns one weight download record.
func (s *Service) GetWeightDownload(ctx context.Context, modelKey string, downloadID int64) (WeightDownload, error) {
	var wd WeightDownload
	var nodeID *int64
	var nodeName *string
	err := s.db.QueryRow(ctx, `SELECT d.id, d.model, d.source, d.status, d.stage, d.progress_bytes, d.total_bytes,
			d.message, d.error, d.error_detail, d.node_id, n.name, d.created_at, d.updated_at, d.started_at, d.finished_at
		FROM prelabel_weight_downloads d LEFT JOIN compute_nodes n ON n.id = d.node_id
		WHERE d.id = $1 AND d.model = $2`, downloadID, modelKey).Scan(
		&wd.ID, &wd.Model, &wd.Source, &wd.Status, &wd.Stage, &wd.ProgressBytes, &wd.TotalBytes,
		&wd.Message, &wd.Error, &wd.ErrorDetail, &nodeID, &nodeName,
		&wd.CreatedAt, &wd.UpdatedAt, &wd.StartedAt, &wd.FinishedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return WeightDownload{}, &Error{Kind: ErrNotFound, Message: "权重下载任务不存在"}
	}
	if err != nil {
		return WeightDownload{}, err
	}
	if nodeID != nil {
		wd.Node = &NodeRef{ID: *nodeID}
		if nodeName != nil {
			wd.Node.Name = *nodeName
		}
	}
	wd.CreatedAt, wd.UpdatedAt = wd.CreatedAt.UTC(), wd.UpdatedAt.UTC()
	wd.StartedAt, wd.FinishedAt = utcPtr(wd.StartedAt), utcPtr(wd.FinishedAt)
	return wd, nil
}

// OpenWeightFile opens a weight file under /data/prelabel/models/ for streaming to a remote trainer node.
func (s *Service) OpenWeightFile(relPath string) (*os.File, os.FileInfo, error) {
	clean := path.Clean("/" + strings.TrimSpace(relPath))
	clean = strings.TrimPrefix(clean, "/")
	if clean == "" || strings.HasPrefix(clean, "..") {
		return nil, nil, &Error{Kind: ErrBadRequest, Message: "权重文件路径无效"}
	}
	full := filepath.Join(s.modelsDir(), filepath.FromSlash(clean))
	rel, err := filepath.Rel(s.modelsDir(), full)
	if err != nil || strings.HasPrefix(rel, "..") {
		return nil, nil, &Error{Kind: ErrBadRequest, Message: "权重文件路径越界"}
	}
	f, err := os.Open(full)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil, &Error{Kind: ErrNotFound, Message: "权重文件不存在"}
		}
		return nil, nil, err
	}
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() {
		_ = f.Close()
		return nil, nil, &Error{Kind: ErrNotFound, Message: "权重文件不存在"}
	}
	return f, fi, nil
}

// ListWeightFiles lists relative paths and sizes of all regular files present for modelKey on the platform server.
func (s *Service) ListWeightFiles(modelKey string) ([]map[string]any, error) {
	spec, ok := FindModelSpec(modelKey)
	if !ok || !IsLocalModel(modelKey) {
		return nil, &Error{Kind: ErrNotFound, Message: "模型不存在"}
	}
	files := []map[string]any{}
	seen := map[string]bool{}
	base := s.modelsDir()
	for _, w := range spec.Weights {
		for _, cand := range append([]string{w.Path}, w.Alternatives...) {
			full := filepath.Join(base, filepath.FromSlash(cand))
			fi, err := os.Stat(full)
			if err != nil {
				continue
			}
			if fi.Mode().IsRegular() {
				if !seen[cand] {
					seen[cand] = true
					files = append(files, map[string]any{"path": cand, "size_bytes": fi.Size()})
				}
				continue
			}
			if fi.IsDir() {
				_ = filepath.WalkDir(full, func(p string, d os.DirEntry, err error) error {
					if err != nil || d.IsDir() {
						return nil
					}
					if info, err := d.Info(); err == nil && info.Mode().IsRegular() {
						rel, rerr := filepath.Rel(base, p)
						if rerr == nil {
							sl := filepath.ToSlash(rel)
							if !seen[sl] {
								seen[sl] = true
								files = append(files, map[string]any{"path": sl, "size_bytes": info.Size()})
							}
						}
					}
					return nil
				})
			}
		}
	}
	return files, nil
}

// extractWeightArchive safely extracts a .zip or .tar/.tar.gz archive into destDir atomically.
func extractWeightArchive(archivePath, fileName, destDir string) error {
	stageDir := destDir + ".extracting"
	_ = os.RemoveAll(stageDir)
	if err := os.MkdirAll(stageDir, 0o755); err != nil {
		return err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(stageDir)
		}
	}()

	lower := strings.ToLower(fileName)
	var extractErr error
	switch {
	case strings.HasSuffix(lower, ".zip"):
		extractErr = extractZipSafe(archivePath, stageDir)
	case strings.HasSuffix(lower, ".tar.gz") || strings.HasSuffix(lower, ".tgz"):
		extractErr = extractTarSafe(archivePath, stageDir, true)
	case strings.HasSuffix(lower, ".tar"):
		extractErr = extractTarSafe(archivePath, stageDir, false)
	default:
		return fmt.Errorf("不支持的压缩格式：%s（请使用 .zip / .tar.gz / .tar）", fileName)
	}
	if extractErr != nil {
		return extractErr
	}
	// If archive has a single top-level directory matching the folder, unwrap it cleanly.
	entries, err := os.ReadDir(stageDir)
	if err != nil {
		return err
	}
	finalSrc := stageDir
	if len(entries) == 1 && entries[0].IsDir() {
		finalSrc = filepath.Join(stageDir, entries[0].Name())
	}
	_ = os.RemoveAll(destDir)
	if err := os.MkdirAll(filepath.Dir(destDir), 0o755); err != nil {
		return err
	}
	if err := os.Rename(finalSrc, destDir); err != nil {
		return err
	}
	if finalSrc != stageDir {
		_ = os.RemoveAll(stageDir)
	}
	cleanup = false
	return nil
}

func extractZipSafe(archivePath, dst string) error {
	zr, err := zip.OpenReader(archivePath)
	if err != nil {
		return err
	}
	defer zr.Close()
	for _, f := range zr.File {
		name := strings.ReplaceAll(f.Name, "\\", "/")
		if name == "" || strings.HasPrefix(name, "/") || strings.Contains(name, "..") || strings.HasPrefix(name, "__MACOSX/") {
			continue
		}
		target := filepath.Join(dst, filepath.FromSlash(name))
		rel, err := filepath.Rel(dst, target)
		if err != nil || strings.HasPrefix(rel, "..") {
			return fmt.Errorf("压缩包包含不安全路径：%s", f.Name)
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		}
		if f.Mode()&os.ModeSymlink != 0 {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(target, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
		if err != nil {
			_ = rc.Close()
			return err
		}
		_, copyErr := io.Copy(out, rc)
		_ = rc.Close()
		_ = out.Close()
		if copyErr != nil {
			return copyErr
		}
	}
	return nil
}

func extractTarSafe(archivePath, dst string, gz bool) error {
	f, err := os.Open(archivePath)
	if err != nil {
		return err
	}
	defer f.Close()
	var r io.Reader = f
	if gz {
		gr, err := gzip.NewReader(f)
		if err != nil {
			return err
		}
		defer gr.Close()
		r = gr
	}
	tr := tar.NewReader(r)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		name := strings.ReplaceAll(hdr.Name, "\\", "/")
		if name == "" || strings.HasPrefix(name, "/") || strings.Contains(name, "..") {
			continue
		}
		target := filepath.Join(dst, filepath.FromSlash(name))
		rel, err := filepath.Rel(dst, target)
		if err != nil || strings.HasPrefix(rel, "..") {
			return fmt.Errorf("压缩包包含不安全路径：%s", hdr.Name)
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			out, err := os.OpenFile(target, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
			if err != nil {
				return err
			}
			_, copyErr := io.Copy(out, tr)
			_ = out.Close()
			if copyErr != nil {
				return copyErr
			}
		}
	}
	return nil
}

func copyFileAtomic(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".tmp"
	out, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
}
