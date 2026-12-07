import service from './index'

/**
 * 获取项目各阶段花费与耗时
 * @param {string} projectId
 */
export const getProjectCost = (projectId) => {
  return service.get(`/api/cost/project/${projectId}`)
}
