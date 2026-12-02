export const PIPELINES_PATH = "/ai/pipelines"
export const NEW_PIPELINE_PATH = "/ai/pipelines/new"

export function pipelineEditorPath(id: number): string {
  return `${PIPELINES_PATH}/${id}`
}

export function newPrelabelFromPipelinePath(templateId: number): string {
  return `/ai/prelabel/new?pipeline_template=${templateId}`
}
