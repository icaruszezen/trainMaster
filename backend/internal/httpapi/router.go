// Package httpapi wires the HTTP routes, middleware and JSON handlers.
package httpapi

import (
	"context"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"github.com/icaruszezen/trainmaster/backend/internal/cicd"
	"github.com/icaruszezen/trainmaster/backend/internal/compute"
	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/dataversion"
	"github.com/icaruszezen/trainmaster/backend/internal/evaluation"
	"github.com/icaruszezen/trainmaster/backend/internal/hostinfo"
	"github.com/icaruszezen/trainmaster/backend/internal/inference"
	"github.com/icaruszezen/trainmaster/backend/internal/labeltaxonomy"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/okpool"
	"github.com/icaruszezen/trainmaster/backend/internal/pipeline"
	"github.com/icaruszezen/trainmaster/backend/internal/prelabel"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/review"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
	"github.com/icaruszezen/trainmaster/backend/internal/storagenode"
	"github.com/icaruszezen/trainmaster/backend/internal/trainerpkg"
	"github.com/icaruszezen/trainmaster/backend/internal/training"
)

// Database is what the handlers need from the database layer;
// *database.DB implements it.
type Database interface {
	Ping(ctx context.Context) error
	ServerVersion(ctx context.Context) (string, error)
	SchemaVersion(ctx context.Context) (int64, error)
}

// Options are the dependencies of the HTTP handler.
type Options struct {
	Logger    *slog.Logger
	DB        Database
	Storage   *storage.Storage
	StartedAt time.Time
	// Web serves every non-/api path (the built frontend). If nil, those
	// paths answer 404 JSON, e.g. during development when Vite serves the UI.
	Web http.Handler
	// TrustedProxies are CIDR prefixes of reverse proxies whose
	// X-Forwarded-For header determines the client IP. Empty: the header
	// is ignored and the TCP peer is the client.
	TrustedProxies []string
	// StorageNodes serves /api/v1/storage (local/remote storage nodes,
	// trainer dataset cache policy, and cross-node migrations). If nil,
	// those routes are not mounted.
	StorageNodes *storagenode.Service
	// Datasets serves /api/v1/datasets. If nil, those routes are not
	// mounted (tests of other areas need no database).
	Datasets *dataset.Service
	// Projects serves /api/v1/projects and the projects of a dataset. It
	// requires Datasets; if either is nil, those routes are not mounted.
	Projects *project.Service
	// LabelTaxonomies serves /api/v1/annotation/labels (reusable label taxonomies).
	// If nil, those routes are not mounted.
	LabelTaxonomies *labeltaxonomy.Service
	// Compute serves /api/v1/compute (training nodes). If nil, those
	// routes are not mounted.
	Compute *compute.Service
	// Models serves /api/v1/models (the model repository) and the models
	// of a project. The conversion tasks of the training nodes
	// (/api/v1/compute/agent/tasks, /model-exports) also need Compute,
	// which identifies the nodes. If nil, those routes are not mounted.
	Models *model.Service
	// Inference serves /api/v1/inference (ephemeral interactive model
	// inference testing) and /api/v1/compute/agent/inference callbacks.
	// If nil, those routes are not mounted.
	Inference *inference.Service
	// DataVersions serves /api/v1/data-versions (数据版本: frozen training
	// sets of a project) and their restore from the recycle bin (with
	// Datasets). If nil, those routes are not mounted.
	DataVersions *dataversion.Service
	// Training serves /api/v1/training (YOLO training jobs) and their
	// compute-node callbacks under /api/v1/compute/agent/training-jobs.
	// If nil, those routes are not mounted.
	Training *training.Service
	// Evaluations serves /api/v1/evaluations (model evaluations) and their
	// compute-node callbacks under /api/v1/compute/agent/evaluations.
	// If nil, those routes are not mounted.
	Evaluations *evaluation.Service
	// Reviews serves /api/v1/reviews (model reviews) and the review
	// records of a dataset (/api/v1/datasets/{id}/reviews, with Datasets).
	// The inference calls of the training nodes
	// (/api/v1/compute/agent/review-inferences) also need Compute. If nil,
	// those routes are not mounted.
	Reviews *review.Service
	// Prelabel serves /api/v1/prelabel (intelligent pre-annotation) and the
	// compute-node callbacks under /api/v1/compute/agent/prelabel. If nil,
	// those routes are not mounted.
	Prelabel *prelabel.Service
	// OKPools serves /api/v1/projects/{projectID}/ok-pools (two-stage OK
	// sample repositories, DINO LOO audits, and immutable snapshots) and
	// compute-node callbacks under /api/v1/compute/agent/ok-audits.
	OKPools *okpool.Service
	// Pipelines serves /api/v1/pipelines (visual node-based AI workflow templates).
	// If nil, those routes are not mounted.
	Pipelines *pipeline.Service
	// CICD serves /api/v1/cicd (automated Model CI/CD iteration loops).
	// If nil, those routes are not mounted.
	CICD *cicd.Service
	// ReviewerTool is the path of the bundled local reviewer for Windows
	// (TM_REVIEWER_TOOL), served by GET /api/v1/reviews/tool/download.
	// Empty, or a file that is not there: none is bundled.
	ReviewerTool string
	// TrainerPackageDir is the source directory of the training node for
	// Windows computers (TM_TRAINER_PACKAGE_DIR), from which (with Compute)
	// GET /api/v1/compute/windows/install.ps1 and /trainer.zip are served.
	// Empty, or a directory that is not complete: none is bundled.
	TrainerPackageDir string
	// Host describes the server machine for GET /api/v1/compute/server,
	// which is mounted only when Host and Compute are both set.
	Host *hostinfo.Host
	// NodeToken is the bearer token training nodes must send to
	// /api/v1/compute/agent/* (TM_NODE_TOKEN). Empty: none is required.
	NodeToken string
	// LocalTrainerMode is the mode of the training node on the server
	// machine (TM_TRAINER_MODE: auto, gpu, cpu or off), which
	// GET /api/v1/compute/server reports so the page's hints for this
	// machine fit it. Empty: not known (null).
	LocalTrainerMode string
}

// plannedModules are API areas reserved for upcoming features. Each answers
// 501 for any method and sub-path until a real router replaces its entry.
var plannedModules = []string{
	"/annotation/tasks",
}

type server struct {
	log             *slog.Logger
	db              Database
	storage         *storage.Storage
	storageNodes    *storagenode.Service
	datasets        *dataset.Service
	projects        *project.Service // nil unless datasets is set
	labelTaxonomies *labeltaxonomy.Service
	compute         *compute.Service
	models          *model.Service
	inference       *inference.Service
	reviews         *review.Service
	prelabel        *prelabel.Service
	okPools         *okpool.Service
	pipelines       *pipeline.Service
	cicd            *cicd.Service
	training        *training.Service
	evaluations     *evaluation.Service
	host            *hostinfo.Host
	nodeToken       string
	startedAt       time.Time
	// localTrainerMode is Options.LocalTrainerMode.
	localTrainerMode string
	// reviewerTool is Options.ReviewerTool.
	reviewerTool string
	// trainerPackage serves Options.TrainerPackageDir; never nil.
	trainerPackage *trainerpkg.Source
	// dataVersions is Options.DataVersions.
	dataVersions *dataversion.Service
}

// NewHandler returns the root HTTP handler.
func NewHandler(o Options) http.Handler {
	s := &server{log: o.Logger, db: o.DB, storage: o.Storage, storageNodes: o.StorageNodes,
		datasets: o.Datasets, labelTaxonomies: o.LabelTaxonomies, compute: o.Compute,
		models: o.Models, inference: o.Inference, reviews: o.Reviews, prelabel: o.Prelabel, okPools: o.OKPools, pipelines: o.Pipelines, cicd: o.CICD, training: o.Training, evaluations: o.Evaluations,
		reviewerTool: o.ReviewerTool, host: o.Host,
		nodeToken: o.NodeToken, localTrainerMode: o.LocalTrainerMode, startedAt: o.StartedAt,
		trainerPackage: trainerpkg.New(o.TrainerPackageDir), dataVersions: o.DataVersions}
	if o.Datasets != nil {
		s.projects = o.Projects
	}

	r := chi.NewRouter()
	r.Use(requestID)
	if len(o.TrustedProxies) > 0 {
		r.Use(middleware.ClientIPFromXFF(o.TrustedProxies...))
	}
	r.Use(
		accessLog(o.Logger),
		recoverer(o.Logger),
		middleware.GetHead,
	)

	r.Route("/api", func(r chi.Router) {
		r.Use(noStore)
		// Set before the sub-routes so they inherit the JSON responders.
		r.NotFound(notFound)
		r.MethodNotAllowed(methodNotAllowed)

		r.Get("/healthz", s.healthz)
		r.Get("/readyz", s.readyz)

		r.Route("/v1", func(r chi.Router) {
			r.Get("/system/info", s.systemInfo)
			if s.storageNodes != nil {
				r.Route("/storage", s.storageRoutes)
			}
			if s.datasets != nil {
				r.Route("/datasets", s.datasetRoutes)
			}
			if s.projects != nil {
				r.Route("/projects", s.projectRoutes)
			}
			if s.labelTaxonomies != nil {
				r.Route("/annotation/labels", s.labelTaxonomyRoutes)
			}
			if s.compute != nil {
				r.Route("/compute", s.computeRoutes)
			}
			if s.models != nil {
				r.Route("/models", s.modelRoutes)
			}
			if s.inference != nil {
				r.Route("/inference", s.inferenceRoutes)
			}
			if s.reviews != nil {
				r.Route("/reviews", s.reviewRoutes)
			}
			if s.prelabel != nil {
				r.Route("/prelabel", s.prelabelRoutes)
			}
			if s.pipelines != nil {
				r.Route("/pipelines", s.pipelineRoutes)
			}
			if s.cicd != nil {
				r.Route("/cicd", s.cicdRoutes)
			}
			if s.dataVersions != nil {
				r.Route("/data-versions", s.dataVersionRoutes)
			}
			if s.training != nil {
				r.Route("/training", s.trainingRoutes)
			}
			if s.evaluations != nil {
				r.Route("/evaluations", s.evaluationRoutes)
			}
			if s.datasets != nil {
				r.Route("/recycle-bin", s.recycleBinRoutes)
			}

			for _, p := range plannedModules {
				r.HandleFunc(p, notImplemented)
				r.HandleFunc(p+"/*", notImplemented)
			}
		})
	})

	if o.Web != nil {
		r.NotFound(o.Web.ServeHTTP)
	} else {
		r.NotFound(notFound)
	}
	// chi rejects methods it does not know (e.g. PROPFIND) at the root,
	// before routing reaches /api.
	apiMethodNotAllowed := noStore(http.HandlerFunc(methodNotAllowed))
	r.MethodNotAllowed(func(w http.ResponseWriter, req *http.Request) {
		if o.Web != nil && !isAPIPath(req.URL.Path) {
			o.Web.ServeHTTP(w, req) // answers 405 itself
			return
		}
		apiMethodNotAllowed.ServeHTTP(w, req)
	})
	return r
}

func isAPIPath(p string) bool {
	return p == "/api" || strings.HasPrefix(p, "/api/")
}
