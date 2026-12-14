const assert = require('node:assert/strict');
const test = require('node:test');
const { render, validateStage, authorizePublication, publishVerdict } = require('./staged-verdict.cjs');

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

const ids = [
  'A1', 'A2', 'A3', 'A4', 'A5', 'B1', 'B2', 'B2b', 'B3', 'B4',
  'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'D1', 'D2', 'D3', 'D4',
  'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'F1', 'F2', 'F3', 'F4', 'F5',
  'G1', 'G2', 'G3', 'H1', 'H2', 'H3', 'I1', 'I2', 'J1', 'J2', 'J3', 'J4',
];

function fixture() {
  return {
    pr: 5553,
    run: 48881877985,
    checks: ids.map(id => ({ id, status: 'PASS', detail: 'Verified data' })),
    charts: [{
      label: 'P90 TTFT',
      url: 'https://inferencemax-app-git-staging-semianalysisai.vercel.app/infx/inference?i_dates=2026-12-11~r48881877985',
    }],
    table: ['| Conc | Rate |', '| --- | --- |', '| 1 | 20 |'],
  };
}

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

test('test comment cannot replace a production verdict', () => {
  const body = render(fixture(), true);
  assert.ok(body.endsWith('<!-- butter-perf-test run=48881877985 -->'));
  assert.ok(!body.includes('computer-verify'));
});

test('complete report includes each check once, chart, table and final run marker', () => {
  const input = fixture();
  const report = render(input);
  assert.match(report, /^## .*Staged run verification: PASS\n/);
  assert.deepEqual(report.match(/\b[A-J]\d+b?\b/g), ids);
  assert.ok(report.includes(input.charts[0].label));
  assert.ok(report.includes(input.charts[0].url));
  assert.ok(report.includes(input.table.join('\n')));
  assert.ok(report.trimEnd().endsWith('<!-- computer-verify run=48881877985 -->'));
});

test('a named check can link evidence from this run only', () => {
  const input = fixture();
  const row = input.checks[0];
  row.detail = 'Head commit: matches';
  row.evidence = 'https://github.com/SemiAnalysisAI/InferenceX/actions/runs/48881877985/job/123';
  assert.ok(render(input).includes('A1 (Head commit): PASS — matches ([evidence](' + row.evidence + '))'));
  row.evidence = row.evidence.replace('48881877985', '123');
  assert.throws(() => render(input));
});

test('preserves code spans and multiple evidence links in a single #5553 check', () => {
  const input = fixture();
  const detail = 'Server `generation_total` vs `records_profiled` ' +
    '([agg_bmk.json](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/48881877985/artifacts/16635147923)) ' +
    '[logs](https://inferencemax-app-git-staging-semianalysisai.vercel.app/api/v1/server-log?id=449600&file=a_b)';
  Object.assign(input.checks.find(c => c.id === 'C4'), { status: 'FAIL', detail: 'Server vs client: ' + detail });
  assert.ok(render(input, true).includes('C4 (Server vs client): FAIL — ' + detail));
});

test('rejects out-of-scope detail markup, including inside a valid-looking link', () => {
  const input = fixture();
  for (const detail of [
    '[x](https://example.org/a)', '[x](https://github.com.example.org/a)',
    '[x](https://github.com:8443/a)', '[x](http://github.com/a)',
    '[x](https://github.com@elsewhere.example/a)', '[x](//github.com/a)',
    '[x](https://github.com/a) [x](https://other.example/a)', '![image](https://github.com/a)',
    '[@someone](https://github.com/a)', 'unquoted @someone', '[<b>](https://github.com/)',
    'broken `span', 'raw https://other.example/a', '[x](javascript:alert(1))',
  ]) {
    input.checks[0].detail = detail;
    assert.throws(() => render(input), detail);
  }
});

test('#5471 E3 escapes a literal rate range without changing links or code', () => {
  const input = fixture();
  const link = '[run](https://github.com/SemiAnalysisAI/InferenceX/pull/5471)';
  const row = input.checks.find(c => c.id === 'E3');
  row.detail = 'Rate ranges: every non-null rate is in [0, 1]; overall equals gpu on every row …';
  assert.ok(render(input).includes('E3 (Rate ranges): PASS — every non-null rate is in \\[0, 1\\]; overall equals gpu on every row …'));
  row.detail = '[0, 1] ' + link + ' `[unchanged]` [x][ref] unmatched ] [';
  assert.ok(render(input).includes('\\[0, 1\\] ' + link + ' `[unchanged]` \\[x\\]\\[ref\\] unmatched \\] \\['));
});

test('a warning overrides passes', () => {
  const input = fixture();
  input.checks[0].status = 'WARN';
  assert.match(render(input), /^## .*Staged run verification: WARN\n/);
});

test('failures precede warnings and both stay outside the collapsed checks', () => {
  const input = fixture();
  input.checks[0].status = 'WARN';
  input.checks.at(-1).status = 'FAIL';
  const report = render(input);
  assert.match(report, /^## .*Staged run verification: FAIL\n/);
  const [visible, collapsed] = report.split('<details>');
  assert.deepEqual(visible.match(/\b[A-J]\d+b?\b/g), ['J4', 'A1']);
  assert.deepEqual(collapsed.match(/\b[A-J]\d+b?\b/g), ids.slice(1, -1));
});

test('B2 does not substitute for missing B2b', () => {
  const input = fixture();
  input.checks = input.checks.filter(check => check.id !== 'B2b');
  assert.throws(() => render(input));
});

test('duplicate checks cannot silently overwrite a failure', () => {
  const input = fixture();
  input.checks[1] = { ...input.checks[0] };
  input.checks[0].status = 'FAIL';
  assert.throws(() => render(input), /duplicate check/);
});

for (const detail of ['Ask @reviewer', 'Hidden\u200Btext']) {
  test('rejects check detail: ' + detail, () => {
    const input = fixture();
    input.checks[0].detail = detail;
    assert.throws(() => render(input));
  });
}

test('original #5553 digest and draft references survive unchanged', () => {
  const input = fixture();
  const lines = [
    "⚠️ J4 (Engine version): WARN — every server log reports vLLM `0.1.dev26190+g7fd7b0f93.d20261201`, a build string with a `.d20261201` dirty suffix, from image `vllm/vllm-openai:amazon-fmr-ergo@sha256:ce9a16ef…` ([run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/48881877985)).",
    "✅ A3 (Row identity): PASS — all 10 rows carry image `vllm/vllm-openai:amazon-fmr-ergo@sha256:ce9a16ef…b40b`, ergo, fp4, vllm, gb300 and tp8/ep8 (7 rows) or tp16/ep16 (3 rows) as the master config sets; `recipe_fingerprint` equals agg_bmk.json per point. Server logs show TP4 x DP2 and TP4 x DP4.",
    "✅ D1 (Speculation on): PASS — every DP rank on every point runs dspark with draft `Amazon-FMR/Ergo-dspark@dd6ea892` and `num_speculative_tokens` 8; each node log has 42 to 409 `SpecDecoding metrics` lines.",
  ];
  for (const line of lines) {
    const [, id, title, status, message] = line.match(/^\S+ (\w+) \(([^)]+)\): (\w+) — (.*)$/);
    Object.assign(input.checks.find(row => row.id === id), { status, detail: title + ': ' + message });
  }
  const body = render(input);
  for (const line of lines) assert.ok(body.includes(line));
});

test('angle brackets are escaped outside code and literal inside it', () => {
  const input = fixture();
  input.checks[0].detail = 'A < B > C <b>ok</b> `<tag>@digest`';
  assert.ok(render(input).includes('A &lt; B &gt; C &lt;b&gt;ok&lt;/b&gt; `<tag>@digest`'));
});

test('a restage posts even an identical verdict before deleting only its earlier marker', () => {
  const input = { ...fixture(), stage: 50 };
  const body = render(input);
  const old = { id: 20, user: { login: 'Klaud-Cold' }, body };
  const other = { ...old, id: 21, user: { login: 'another' } };
  const shadow = { ...old, id: 22, body: render(input, true) };
  const calls = [];
  const posted = publishVerdict(input, [old, other, shadow], body, (args, data) => {
    calls.push([args[2] || 'GET', args[0]]);
    if (args[2] === 'POST') return { ...old, id: 60, body: data.body };
    if (args.length === 1) return old;
  });
  assert.equal(posted.id, 60);
  const path = 'repos/SemiAnalysisAI/InferenceX/issues/';
  assert.deepEqual(calls, [['POST', path + '5553/comments'], ['GET', path + 'comments/20'],
    ['DELETE', path + 'comments/20']]);
  const retry = [];
  publishVerdict(input, [old, posted], body, args => { retry.push(args[2] || 'GET'); return old; });
  assert.deepEqual(retry, ['GET', 'DELETE']);
});

test('a failed or mismatched post never removes the old verdict', () => {
  const input = { ...fixture(), stage: 50 };
  const body = render(input, true);
  const old = { id: 20, user: { login: 'Klaud-Cold' }, body };
  for (const response of [null, { ...old, id: 65, body: 'changed' },
    { ...old, id: 65, user: { login: 'another' } }]) {
    const calls = [];
    assert.throws(() => publishVerdict(input, [old], body, args => {
      calls.push(args[2]);
      if (!response) throw Error('Post failed');
      return response;
    }));
    assert.deepEqual(calls, ['POST']);
  }
});

test('rejects charts hosted outside staging', () => {
  const input = fixture();
  input.charts[0].url = input.charts[0].url.replace('vercel.app', 'vercel.app.example.org');
  assert.throws(() => render(input));
});
