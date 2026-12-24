import type {
  PipelineStep as PrelabelPipelineStep,
  PrelabelModelKey,
} from "@/features/prelabel/api"

export type PipelineNodeType =
  | "start"
  | "end"
  | "dinov2"
  | "dinov3"
  | "anomalib"
  | "musc"
  | "llmdet"
  | "groundingdino"
  | "yoloe26"
  | "wevisone"
  | "locateanything"
  | "sam2"
  | "sam3"
  | "vlm"
  | "yolo"
  | "opencv"
  | "domain_group"
  | "box_filter"
  | "result_merge"
  | "if_else"

export type PipelineNodeCategory = "io" | "ai_model" | "repo_model" | "control"

export type PipelinePortType =
  | "image"
  | "image_list"
  | "boxes"
  | "masks"
  | "heatmap"
  | "points"
  | "verdict"
  | "number"
  | "text"
  | "boolean"

export type PipelineTemplateCategory = "local" | "vlm" | "dag" | "custom"

export type InputBindingMode = "ref" | "static" | "none"

export type PortSpec = {
  key: string
  label: string
  type: PipelinePortType
  required?: boolean
  default_enabled?: boolean
  description?: string
}

export type NodeSpec = {
  type: PipelineNodeType
  name: string
  short_name: string
  category: PipelineNodeCategory
  description: string
  accent_color: string
  is_prelabel_model?: boolean
  is_local_model?: boolean
  commercial_restricted?: boolean
  license_warning?: string
  inputs: PortSpec[]
  outputs: PortSpec[]
  output_handles: string[]
  accepts_multi_inputs?: boolean
  multi_input_prefix?: string
  multi_input_type?: PipelinePortType
  min_multi_inputs?: number
  default_params: Record<string, unknown>
}

export type PortTypeMeta = {
  type: PipelinePortType
  label: string
  color: string
}

export type NodeCatalogResponse = {
  nodes: NodeSpec[]
  port_types: PortTypeMeta[]
}

export type NodePosition = {
  x: number
  y: number
}

export type InputBinding = {
  mode: InputBindingMode
  source_node_id?: string
  source_output?: string
  static_value?: unknown
}

export type NodeOutputField = {
  key: string
  label: string
  type: PipelinePortType
  enabled: boolean
  builtin?: boolean
  required?: boolean
  description?: string
}

export type NodeBinding = {
  mode?: "auto" | "service" | "node" | "vlm_preset" | "warehouse_model"
  service_id?: number | null
  node_id?: number | null
  device?: string
  vlm_preset_id?: number | null
  warehouse_model_id?: number | null
  warehouse_project_id?: number | null
  warehouse_model_name?: string
  warehouse_model_task?: string
}

export type PipelineNode = {
  id: string
  type: PipelineNodeType
  title: string
  description?: string
  position: NodePosition
  inputs: Record<string, InputBinding>
  outputs: NodeOutputField[]
  params: Record<string, unknown>
  binding?: NodeBinding
}

export type PipelineEdge = {
  id: string
  source: string
  source_handle: string
  target: string
  target_handle: string
}

export type PipelineGraph = {
  version: number
  nodes: PipelineNode[]
  edges: PipelineEdge[]
}

export type ValidationIssue = {
  severity: "error" | "warning"
  code: string
  node_id?: string
  edge_id?: string
  port_key?: string
  message: string
}

export type PrelabelCompilation = {
  compatible: boolean
  reasons: string[]
  steps: (PrelabelPipelineStep & {
    service_id?: number | null
    node_id?: number | null
    device?: string
  })[]
  needs_ok_samples: boolean
  uses_vlm: boolean
  produces_heatmaps: boolean
  produces_masks: boolean
  needs_input_boxes: boolean
  suggested_box_source?: string
  default_target_node_id?: number | null
  default_device?: string
}

export type ValidationResult = {
  valid: boolean
  errors: ValidationIssue[]
  warnings: ValidationIssue[]
  topological_order: string[]
  prelabel_compatible: boolean
  prelabel: PrelabelCompilation
}

export type PipelineTemplate = {
  id: number
  name: string
  description: string
  category: PipelineTemplateCategory
  tags: string[]
  graph: PipelineGraph
  is_builtin: boolean
  builtin_key?: string
  node_count: number
  is_valid: boolean
  prelabel_compatible: boolean
  model_keys: string[]
  validation: ValidationResult
  created_at: string
  updated_at: string
}

export type CreatePipelineTemplateInput = {
  name: string
  description: string
  category?: PipelineTemplateCategory
  tags?: string[]
  graph: PipelineGraph
}

export type UpdatePipelineTemplateInput = {
  name?: string
  description?: string
  category?: PipelineTemplateCategory
  tags?: string[]
  graph?: PipelineGraph
}

export type PipelineExportPayload = {
  format: string
  version: number
  exported_at: string
  name: string
  description: string
  category: PipelineTemplateCategory
  tags: string[]
  graph: PipelineGraph
}

export type ImportPipelineTemplateInput = {
  format?: string
  version?: number
  name?: string
  description?: string
  category?: PipelineTemplateCategory
  tags?: string[]
  graph: PipelineGraph
}

export type ConditionRule = {
  id: string
  source_node_id: string
  source_output: string
  operator: string
  value: string
}

export function isPrelabelModelType(t: PipelineNodeType): t is PrelabelModelKey {
  return (
    t === "dinov2" ||
    t === "dinov3" ||
    t === "anomalib" ||
    t === "musc" ||
    t === "llmdet" ||
    t === "groundingdino" ||
    t === "yoloe26" ||
    t === "wevisone" ||
    t === "locateanything" ||
    t === "sam2" ||
    t === "sam3" ||
    t === "vlm" ||
    t === "opencv" ||
    t === "yolo" ||
    t === "domain_group"
  )
}
