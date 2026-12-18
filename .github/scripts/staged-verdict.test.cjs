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
  const another = { ...bot, body: bot.body.replace('48881877985', '42') };
  validateStage(input, [{ ...another, id: 19 }, command, bot]);
  validateStage(input, [command, bot,
    { ...another, id: 23, body: another.body.replace('succeeded', 'failed') }]);
  assert.throws(() => validateStage(input, [command, bot, { ...another, id: 23 }]),
    /A later staging succeeded/);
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

const minute = n => '2026-01-01T00:' + String(n).padStart(2, '0') + ':00Z';
const callback = {
  id: 50, user: { login: 'github-actions[bot]' }, body: '', created_at: minute(10), updated_at: minute(12),
};
const verdict = (id, body, at) => ({
  id, user: publisher, body, created_at: minute(at), updated_at: minute(at),
});
const path = 'repos/SemiAnalysisAI/InferenceX/issues/';
const forRun = (body, run) => body.replace(/run=\d+ -->$/, 'run=' + run + ' -->');

test('a verdict for a new run edits the one verdict on the PR and touches no other comment', () => {
  const input = { ...fixture(), stage: 50 };
  const body = input.body;
  const old = verdict(20, forRun(body, 42), 5);
  const other = { ...old, id: 21, user: { ...publisher, id: 1 } };
  const shadow = verdict(22, fixture('test').body, 6);
  const calls = [];
  const kept = publishVerdict(input, [old, other, shadow, callback], body, (args, data) => {
    if (args[0] === 'user') return publisher;
    calls.push([args[2] || 'GET', args[0]]);
    return args[2] === 'PATCH' ? { ...old, body: data.body, updated_at: minute(30) } : old;
  });
  assert.deepEqual([kept.id, kept.body, kept.created_at], [20, body, minute(5)]);
  assert.deepEqual(calls, [['GET', path + 'comments/20'], ['PATCH', path + 'comments/20']]);
});

test('two earlier verdicts collapse into the newest one', () => {
  const input = { ...fixture(), stage: 50 };
  const first = verdict(20, forRun(input.body, 42), 3);
  const second = verdict(30, forRun(input.body, 43), 6);
  const calls = [];
  const kept = publishVerdict(input, [first, second, callback], input.body, (args, data) => {
    if (args[0] === 'user') return publisher;
    calls.push([args[2] || 'GET', args[0]]);
    if (args[2] === 'PATCH') return { ...second, body: data.body, updated_at: minute(30) };
    return args[0].endsWith('/20') ? first : second;
  });
  assert.equal(kept.id, 30);
  assert.deepEqual(calls, [['GET', path + 'comments/30'], ['PATCH', path + 'comments/30'],
    ['GET', path + 'comments/20'], ['DELETE', path + 'comments/20']]);
});

test('a restage posts an identical verdict before deleting the earlier copy', () => {
  const input = { ...fixture(), stage: 50 };
  const body = input.body;
  const old = verdict(20, body, 5);
  const calls = [];
  const posted = publishVerdict(input, [old, callback], body, (args, data) => {
    if (args[0] === 'user') return publisher;
    calls.push([args[2] || 'GET', args[0]]);
    if (args[2] === 'POST') return { ...verdict(60, data.body, 30) };
    return old;
  });
  assert.equal(posted.id, 60);
  assert.deepEqual(calls, [['POST', path + '5553/comments'], ['GET', path + 'comments/20'],
    ['DELETE', path + 'comments/20']]);
  const first = verdict(15, forRun(body, 42), 3);
  const retry = [];
  publishVerdict(input, [first, old, callback, posted], body, args => {
    if (args[0] === 'user') return publisher;
    retry.push([args[2] || 'GET', args[0]]);
    return args[0].endsWith('/15') ? first : old;
  });
  assert.deepEqual(retry, [['GET', path + 'comments/20'], ['DELETE', path + 'comments/20'],
    ['GET', path + 'comments/15'], ['DELETE', path + 'comments/15']]);
});

test('a failed or mismatched write never removes another verdict', () => {
  const input = { ...fixture(), stage: 50 };
  const stale = verdict(20, input.body, 5);
  const earlier = verdict(15, forRun(input.body, 42), 3);
  const changed = verdict(20, forRun(input.body, 43), 5);
  const edited = { ...changed, body: input.body, updated_at: minute(30) };
  for (const [existing, method, response] of [
    [stale, 'POST', null], [stale, 'POST', { ...verdict(65, 'changed', 30) }],
    [stale, 'POST', { ...verdict(65, input.body, 30), user: { ...publisher, id: 1 } }],
    [stale, 'POST', { ...stale, id: 40, updated_at: minute(30) }],
    [stale, 'POST', verdict(65, input.body, 12)],
    [changed, 'PATCH', null], [changed, 'PATCH', { ...edited, body: 'changed' }],
    [changed, 'PATCH', { ...edited, user: { login: 'another' } }],
    [changed, 'PATCH', { ...edited, id: 21 }], [changed, 'PATCH', { ...edited, updated_at: minute(12) }],
  ]) {
    const calls = [];
    assert.throws(() => publishVerdict(input, [earlier, existing, callback], input.body, args => {
      if (args[0] === 'user') return publisher;
      if (!args[2]) return args[0].endsWith('/15') ? earlier : existing;
      calls.push(args[2]);
      if (!response) throw Error('Write failed');
      return response;
    }));
    assert.deepEqual(calls, [method]);
  }
});

test('rechecks each previous verdict before editing or deleting it', () => {
  const input = { ...fixture(), stage: 50 };
  const old = verdict(20, forRun(input.body, 42), 5);
  const posted = verdict(60, input.body, 30);
  for (const [comments, current] of [
    [[old, callback, posted], { ...old, user: { ...publisher, id: 1 } }],
    [[old, callback, posted], { ...old, body: old.body + '\nlater edit' }],
    [[old, callback], { ...old, body: 'edited by hand\n' + old.body }],
    [[old, callback], { ...old, id: 21 }],
  ]) {
    const calls = [];
    assert.throws(() => publishVerdict(input, comments, input.body, args => {
      if (args[0] === 'user') return publisher;
      calls.push(args[2] || 'GET');
      return current;
    }), /Previous verdict changed/);
    assert.deepEqual(calls, ['GET']);
  }
});

test('ambiguous earlier verdicts or a missing staging callback stop the publication before any write', () => {
  const input = { ...fixture(), stage: 50 };
  const earlier = [1, 2, 3, 4].map(n => verdict(20 + n, forRun(input.body, 40 + n), n));
  for (const [comments, message] of [
    [[...earlier, callback], /Ambiguous previous verdict/],
    [[earlier[0], earlier[1], verdict(30, input.body, 5), callback], /Ambiguous previous verdict/],
    [[earlier[0]], /Missing staging callback/],
  ]) {
    const calls = [];
    assert.throws(() => publishVerdict(input, comments, input.body, args => {
      calls.push(args);
      return publisher;
    }), message);
    assert.deepEqual(calls, [['user']]);
  }
});
