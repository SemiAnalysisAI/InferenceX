const assert = require('node:assert/strict');
const test = require('node:test');
const { parseReport, validateStage, authorizePublication, publishVerdict } = require('./staged-verdict.cjs');

test('a configured webhook must delegate publication explicitly', () => {
  const env = { WEBHOOK_CONFIGURED: 'true', LIVE_ENABLED: 'true' };
  const input = { pr: 7, run: 42, stage: 123 };
  assert.throws(() => authorizePublication('publish', input, env));
  assert.throws(() => authorizePublication('publish', input, { ...env, DELEGATES_PUBLISH: 'false' }));
  const delegated = { ...env, DELEGATES_PUBLISH: 'true' };
  authorizePublication('publish', input, delegated);
  assert.throws(() => authorizePublication('publish', input, { ...delegated, LIVE_ENABLED: 'false' }));
  assert.throws(() => authorizePublication('publish', input, { LIVE_ENABLED: 'true' }));
  authorizePublication('publish', input, { LIVE_ENABLED: 'true', WEBHOOK_CONFIGURED: 'false' });
  assert.throws(() => authorizePublication('test', input, { LIVE_ENABLED: 'true' }));
  authorizePublication('test', { pr: 5553, run: 48881877985, stage: 7682404349 }, env);
});

function fixture(mode = 'publish') {
  const tag = mode === 'test' ? 'butter-perf-test' : 'computer-verify';
  return {
    pr: 5553, run: 48881877985, stage: 7682404349, workflow: 49177670015, mode,
    body: '## Staged run verification: FAIL\n\n' +
      'E3: [0, 1] `image@sha256:abc` [run](https://github.com/SemiAnalysisAI/InferenceX)\n' +
      '<details><summary>Checks</summary>\n\n`x < y`\n</details>\n' +
      '<!-- ' + tag + ' run=48881877985 -->',
  };
}

test('dispatch accepts decimal identifiers and preserves worker Markdown byte for byte', () => {
  const report = fixture();
  assert.deepEqual(parseReport({ ...report, pr: '5553', run: '48881877985',
    stage: '7682404349', workflow: '49177670015' }), report);
  for (const pr of ['0', '1e3', '-1', '9007199254740992']) {
    assert.throws(() => parseReport({ ...report, pr }));
  }
});

test('requires the matching mode, first line, run and exact last line', () => {
  const input = fixture();
  parseReport(fixture('test'));
  parseReport(fixture('preview'));
  for (const change of [
    { mode: 'test' }, { mode: 'other' }, { run: 42 }, { body: 'prefix\n' + input.body },
    { body: input.body.slice(1) }, { body: input.body.replace('verification:', 'report:') },
    { body: input.body + '\n' }, { body: input.body + ' ' }, { body: undefined },
  ]) assert.throws(() => parseReport({ ...input, ...change }));
  assert.throws(() => parseReport({ ...fixture('test'), mode: 'publish' }));
});

test('accepts only the checklist skip sentence and its marker for this run', () => {
  const input = fixture();
  const first = 'Staged run verification skipped: run [48881877985](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/48881877985) has no staged benchmark results, so there is nothing to check. This verification covers fixed-sequence and agentic runs.';
  const body = first + '\n\n<!-- computer-verify run=48881877985 -->';
  assert.equal(parseReport({ ...input, body }).body, body);
  assert.throws(() => parseReport({ ...input, body: body.replace('48881877985', '42') }));
  assert.throws(() => parseReport({ ...input, body: body.replace('\n\n', '\nextra\n') }));
});

test('the limit is strictly below 65000 UTF-8 bytes', () => {
  const input = fixture();
  const base = '## Staged run verification: WARN\n⚠️\n<!-- computer-verify run=48881877985 -->';
  const body = base.replace('⚠️', '⚠️' + 'a'.repeat(64999 - Buffer.byteLength(base)));
  assert.equal(parseReport({ ...input, body }).body, body);
  assert.throws(() => parseReport({ ...input, body: body.replace('WARN', 'WARN!') }));
});

test('only the latest matching successful staging after an explicit request qualifies', () => {
  const input = { ...fixture(), stage: 22, workflow: 99 };
  const command = { id: 20, body: '/stage-results 48881877985', user: { login: 'requester' } };
  const bot = {
    id: 22, user: { login: 'github-actions[bot]' },
    body: '<!-- stage-results run=48881877985 status=succeeded -->\n' +
      '[Staging workflow](https://github.com/SemiAnalysisAI/InferenceX-app/actions/runs/99)',
  };
  validateStage(input, [command, bot]);
  for (const body of ['/use\t48881877985', '/use  48881877985', '/stage-results', '/stage-results\n48881877985']) {
    validateStage(input, [{ ...command, body }, bot]);
  }
  assert.throws(() => validateStage(input, [{ ...command, body: '/use' }, bot]));
  assert.throws(() => validateStage(input, [command, bot,
    { ...bot, id: 23, body: '@requester staging [run 48881877985](url)' }]));
  assert.throws(() => validateStage(input, [bot]));
  assert.throws(() => validateStage(input, [command, { ...bot, user: command.user }]));
  assert.throws(() => validateStage({ ...input, workflow: 10 }, [command, bot]));
  assert.throws(() => validateStage(input, [command, bot, { ...bot, id: 23 }]));
});

const publisher = { id: 256449835, login: 'butter-robot-infx' };

test('rejects an unexpected publisher before any comment operation', () => {
  const input = fixture();
  for (const user of [null, {}, { login: publisher.login }, { ...publisher, id: 1 },
    { ...publisher, id: String(publisher.id) }, { ...publisher, login: 'unexpected' }]) {
    const calls = [];
    assert.throws(() => publishVerdict(input, [], input.body, args => {
      calls.push(args);
      return user;
    }), /Publisher identity mismatch/);
    assert.deepEqual(calls, [['user']]);
  }
});

test('a restage posts even an identical verdict before deleting only its earlier marker', () => {
  const input = { ...fixture(), stage: 50 };
  const body = input.body;
  const old = { id: 20, user: publisher, body };
  const other = { ...old, id: 21, user: { ...publisher, id: 1 } };
  const shadow = { ...old, id: 22, body: fixture('test').body };
  const calls = [];
  const posted = publishVerdict(input, [old, other, shadow], body, (args, data) => {
    if (args[0] === 'user') return publisher;
    calls.push([args[2] || 'GET', args[0]]);
    if (args[2] === 'POST') return { ...old, id: 60, body: data.body };
    if (args.length === 1) return old;
  });
  assert.equal(posted.id, 60);
  const path = 'repos/SemiAnalysisAI/InferenceX/issues/';
  assert.deepEqual(calls, [['POST', path + '5553/comments'], ['GET', path + 'comments/20'],
    ['DELETE', path + 'comments/20']]);
  const retry = [];
  publishVerdict(input, [old, posted], body, args => {
    if (args[0] === 'user') return publisher;
    retry.push(args[2] || 'GET');
    return old;
  });
  assert.deepEqual(retry, ['GET', 'DELETE']);
});

test('a failed or mismatched post never removes the old verdict', () => {
  const input = { ...fixture(), stage: 50 };
  const body = fixture('test').body;
  const old = { id: 20, user: publisher, body };
  for (const response of [null, { ...old, id: 65, body: 'changed' },
    { ...old, id: 65, user: { ...publisher, id: 1 } },
    { ...old, id: 65, user: { login: 'another' } }]) {
    const calls = [];
    assert.throws(() => publishVerdict(input, [old], body, args => {
      if (args[0] === 'user') return publisher;
      calls.push(args[2]);
      if (!response) throw Error('Post failed');
      return response;
    }));
    assert.deepEqual(calls, ['POST']);
  }
});

test('cleanup rechecks the account ID before deleting a previous verdict', () => {
  const input = { ...fixture(), stage: 50 };
  const old = { id: 20, user: publisher, body: input.body };
  const posted = { ...old, id: 60 };
  const calls = [];
  assert.throws(() => publishVerdict(input, [old, posted], input.body, args => {
    if (args[0] === 'user') return publisher;
    calls.push(args[2] || 'GET');
    return { ...old, user: { ...publisher, id: 1 } };
  }), /Previous verdict changed/);
  assert.deepEqual(calls, ['GET']);
});
