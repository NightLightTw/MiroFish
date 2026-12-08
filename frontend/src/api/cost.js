import service from './index'

/**
 * 获取项目各阶段花费与耗时
 * @param {string} projectId
 */
export const getProjectCost = (projectId) => {
  return service.get(`/api/cost/project/${projectId}`)
}

/**
 * ChatGPT 方案目前用量，以及各模擬最近一次執行用掉的額度
 * @param {string} projectId
 */
export const getProjectPlanUsage = (projectId) => {
  return service.get(`/api/cost/project/${projectId}/plan-usage`)
}
