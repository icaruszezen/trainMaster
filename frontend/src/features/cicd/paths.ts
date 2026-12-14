export const CICD_LIST_PATH = "/ai/cicd"
export const CICD_NEW_PATH = "/ai/cicd/new"

export function cicdDetailPath(id: number): string {
  return `/ai/cicd/${id}`
}

export function newCICDFromPipelinePath(templateId: number): string {
  return `/ai/cicd/new?template=${templateId}`
}
