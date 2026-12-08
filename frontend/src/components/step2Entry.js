// What Step 2 does when it opens, by simulation status. Preparation calls paid
// models, so no entry starts one: only confirming the roster does.
const ENTRY_BY_STATUS = {
  created: 'roster',
  failed: 'roster',
  preparing: 'resume'
}

// status is undefined when the simulation could not be read.
export const step2Entry = (status) => {
  if (!status) return 'retry'
  return ENTRY_BY_STATUS[status] || 'load'
}
