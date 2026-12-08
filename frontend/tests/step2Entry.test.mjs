import assert from 'node:assert/strict'
import { test } from 'node:test'

import { step2Entry } from '../src/components/step2Entry.js'

const STATUSES = ['created', 'preparing', 'ready', 'running', 'stopping', 'paused', 'stopped', 'completed', 'failed']

test('a failed status read only offers a retry', () => {
  assert.equal(step2Entry(undefined), 'retry')
  assert.equal(step2Entry(null), 'retry')
})

test('a simulation that is preparing only resumes progress polling', () => {
  assert.equal(step2Entry('preparing'), 'resume')
})

test('an unprepared or failed simulation shows the roster first', () => {
  assert.equal(step2Entry('created'), 'roster')
  assert.equal(step2Entry('failed'), 'roster')
})

test('a prepared simulation loads what it has, stopping included', () => {
  for (const status of ['ready', 'running', 'stopping', 'paused', 'stopped', 'completed']) {
    assert.equal(step2Entry(status), 'load')
  }
})

test('no status starts a preparation on entry', () => {
  for (const status of [...STATUSES, undefined, 'something-new']) {
    assert.ok(['retry', 'resume', 'roster', 'load'].includes(step2Entry(status)))
  }
})
