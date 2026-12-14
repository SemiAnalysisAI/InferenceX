const { execFileSync } = require('node:child_process');
const assert = require('node:assert/strict');
const fs = require('node:fs');

const repo = 'SemiAnalysisAI/InferenceX';
const staging = new URL(process.env.STAGING_APP_URL ??
  'https://inferencemax-app-git-staging-semianalysisai.vercel.app').origin;
const appRepo = process.env.APP_REPO ?? 'SemiAnalysisAI/InferenceX-app';
const ids = 'A1 A2 A3 A4 A5 B1 B2 B2b B3 B4 C1 C2 C3 C4 C5 C6 D1 D2 D3 D4 E1 E2 E3 E4 E5 E6 E7 F1 F2 F3 F4 F5 G1 G2 G3 H1 H2 H3 I1 I2 J1 J2 J3 J4'.split(' ');
const icons = new Map([['FAIL', '❌'], ['WARN', '⚠️'], ['PASS', '✅'], ['N/A', '➖']]);

function number(n) {
  assert(Number.isSafeInteger(n) && n > 0, 'Expected a positive integer');
  return n;
}

function singleLine(s) {
  assert(typeof s === 'string' && s.trim() && s.length <= 1400, 'Invalid evidence length');
  assert(!/[\p{Cc}\p{Cf}\u2028\u2029\\]/u.test(s), 'Invalid formatting');
}

function plain(s) {
  singleLine(s);
  assert(!/[@\[\]]|:\/\/|www\./iu.test(s), 'Unexpected link or mention');
  return s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
    .replace(/[*`~]|(?<!\w)_|_(?!\w)/g, '\\$&');
}

function formatDetail(s) {
  singleLine(s);
  // Parse the name before Markdown so a URL or code span cannot split the title.
  const parts = /^([^:`\[\]]{1,64}): (.+)$/.exec(s);
  const title = parts ? plain(parts[1]) : '';
  const body = parts ? parts[2] : s;
  // Prefer a complete link. Escape prose brackets, but don't swallow a malformed link destination.
  const token = /`[^`]+`|\[([^\[\]`]+)\]\((https:\/\/[^\s()`\[\]]+)\)|[^`\[\]]+|\[|\](?!\()/uy;
  let text = '';
  while (token.lastIndex < body.length) {
    const match = token.exec(body);
    assert(match, 'Malformed inline Markdown');
    const [raw, label, href] = match;
    if (href) {
      const url = new URL(href);
      assert(!text.endsWith('!') && label.trim() && !/[<>@]/.test(raw) && !url.username && !url.password &&
        url.protocol === 'https:' && [staging, 'https://github.com'].includes(url.origin) &&
        !/&#|&[a-z]+;/iu.test(href), 'Invalid inline link');
      text += raw;
    } else if (raw === '[' || raw === ']') {
      text += '\\' + raw;
    } else if (raw.startsWith('`')) {
      assert(!text.endsWith('`'), 'Adjacent delimiters are not supported');
      text += raw;
    } else {
      text += raw.trim() ? plain(raw) : raw;
    }
  }
  return { title, text };
}

function render({ pr, run, checks, charts, table }, test = false) {
  number(pr);
  number(run);
  assert(Array.isArray(checks) && checks.length === ids.length, 'Expected all 44 checks');
  const rows = new Map();
  for (const { id, status, detail, evidence } of checks) {
    assert(ids.includes(id) && !rows.has(id) && icons.has(status), 'Invalid or duplicate check');
    const { title: name, text } = formatDetail(detail);
    const title = name ? id + ' (' + name + ')' : id;
    let link = '';
    if (evidence !== undefined) {
      assert(typeof evidence === 'string' && !/[\s()<>\\]/.test(evidence));
      const url = new URL(evidence);
      const runPath = '/' + repo + '/actions/runs/' + run;
      const action = url.origin === 'https://github.com' &&
        (url.pathname === runPath || (url.pathname.startsWith(runPath + '/') &&
          /^\/(job|artifacts|attempts)\/\d+$/.test(url.pathname.slice(runPath.length))));
      const log = url.origin === staging &&
        /^\/api\/v1\/(server-log|server-log-files|trace-server-metrics|request-chart-data)$/.test(url.pathname) &&
        /^\d+$/.test(url.searchParams.get('id'));
      assert(!url.username && !url.password && (action || log), 'Invalid evidence target');
      link = ' ([evidence](' + evidence + '))';
    }
    rows.set(id, { status, text: icons.get(status) + ' ' + title + ': ' + status + ' — ' +
      text + link });
  }
  const lines = status => ids.filter(id => rows.get(id).status === status).map(id => rows.get(id).text);
  const result = lines('FAIL').length ? 'FAIL' : lines('WARN').length ? 'WARN' : 'PASS';
  assert(Array.isArray(charts) && charts.length > 0 && charts.length <= 32, 'Missing or excessive charts');
  const plots = charts.map(({ url, label, image }) => {
    assert(typeof url === 'string' && !/[\s()<>\\]/.test(url), 'Invalid chart URL');
    const target = new URL(url);
    assert(target.origin === staging && !target.username && !target.password &&
      target.pathname === '/infx/inference' && !target.hash &&
      target.searchParams.get('i_dates')?.split('~').includes('r' + run), 'Wrong staging target');
    const title = plain(label);
    if (image) assert(/^https:\/\/github\.com\/user-attachments\/assets\/[a-f0-9-]{36}$/.test(image),
      'Invalid chart asset');
    return title + '\n' + (image ? '![' + title + '](' + image + ')\n' : '') +
      '[Open this chart on staging](' + url + ')';
  });
  assert(Array.isArray(table) && table.length >= 3 && table.length <= 300, 'Invalid point table');
  const points = table.map(line => {
    assert(typeof line === 'string' && line.startsWith('|') && line.endsWith('|') &&
      line.split('|').length === table[0].split('|').length, 'Invalid table row');
    return plain(line);
  });
  assert(/^\|[ |:-]+\|$/.test(points[1]), 'Invalid table separator');
  const tag = test ? 'butter-perf-test' : 'computer-verify';
  const body = [
    '## ' + icons.get(result) + (test ? ' Butter test: ' : ' ') + 'Staged run verification: ' + result,
    'Automated check of the data staged from run [' + run + '](https://github.com/' + repo +
      '/actions/runs/' + run + '): the ingested rows, logs, artifacts and staging charts. ' +
      'This is separate from the PR review verdict.',
    ...lines('FAIL'), ...lines('WARN'),
    '<details>\n<summary>Passed and not applicable checks</summary>',
    ...lines('PASS'), ...lines('N/A'), '</details>',
    '<details>\n<summary>Staging charts and per-point table</summary>',
    ...plots, points.join('\n'), '</details>',
    '<!-- ' + tag + ' run=' + run + ' -->',
  ].join('\n\n');
  assert(Buffer.byteLength(body) < 65000, 'Comment too large');
  return body;
}

function validateStage(input, comments) {
  const { pr, run, stage, workflow } = input;
  [pr, run, stage, workflow].forEach(number);
  const bot = comments.find(c => c.id === stage);
  const marker = '<!-- stage-results run=' + run + ' status=succeeded -->';
  assert(bot?.user.login === 'github-actions[bot]' && bot.body.startsWith(marker + '\n') &&
    bot.body.includes('[Staging workflow](https://github.com/' + appRepo + '/actions/runs/' + workflow + ')'),
    'Not a successful staging callback for this PR and workflow');
  const matches = body => {
    const command = body.trim().split(/\s+/u);
    return command.length === 1 ? command[0] === '/stage-results' :
      command.length === 2 && ['/stage-results', '/use'].includes(command[0]) && command[1] === String(run);
  };
  assert(comments.some(c => c.id < stage && matches(c.body)),
    'No preceding staging command');
  assert(!comments.some(c => c.user.login === 'github-actions[bot]' && c.id > stage &&
    (c.body.startsWith('<!-- stage-results run=' + run + ' ') ||
      c.body.includes(' staging [run ' + run + ']('))), 'Superseded staging');
}

function gh(args, payload) {
  const output = execFileSync('gh', ['api', ...args], {
    input: payload && JSON.stringify(payload), encoding: 'utf8', maxBuffer: 32 * 1024 * 1024,
  });
  return output.trim() ? JSON.parse(output) : null;
}

function authorizePublication(mode, input, env) {
  if (mode === 'test') {
    assert(input.pr === 5553 && input.run === 48881877985 && input.stage === 7682404349,
      'Test limited to the approved staging');
    return;
  }
  assert(mode === 'publish' && env.LIVE_ENABLED === 'true', 'Live publishing disabled');
  assert(env.WEBHOOK_CONFIGURED === 'false' ||
    (env.WEBHOOK_CONFIGURED === 'true' && env.DELEGATES_PUBLISH === 'true'),
    'Webhook publication must be explicitly delegated to Actions');
}

function main() {
  const { verdict, mode } = JSON.parse(fs.readFileSync(process.env.GITHUB_EVENT_PATH)).inputs;
  const input = JSON.parse(verdict);
  assert(['preview', 'test', 'publish'].includes(mode));
  const test = mode === 'test';
  const body = render(input, test);
  const path = 'repos/' + repo + '/issues/' + input.pr + '/comments';
  const comments = gh([path + '?per_page=100', '--paginate', '--slurp']).flat();
  validateStage(input, comments);
  if (mode === 'preview' || process.env.PREVIEW_ONLY === 'true') {
    console.log('Validated staged verdict for PR #' + input.pr);
    return;
  }
  authorizePublication(mode, input, process.env);
  assert(gh(['user']).login === 'Klaud-Cold', 'Publisher identity mismatch');
  console.log(publishVerdict(input, comments, body, gh).html_url);
}

function publishVerdict(input, comments, body, api) {
  const marker = body.split('\n').at(-1);
  const matches = c => c.user.login === 'Klaud-Cold' && c.body.trim().split('\n').at(-1) === marker;
  const previous = comments.filter(matches).sort((a, b) => b.id - a.id);
  // A retry after a failed cleanup must not create a third copy.
  const latest = previous[0];
  const retry = latest && latest.id > input.stage && latest.body === body;
  assert(previous.length <= (retry ? 2 : 1), 'Ambiguous previous verdict');
  const path = 'repos/' + repo + '/issues/' + input.pr + '/comments';
  const posted = retry ? latest : api([path, '--method', 'POST', '--input', '-'], { body });
  assert(posted.user.login === 'Klaud-Cold' && posted.body === body &&
    number(posted.id) > input.stage, 'Unexpected publication result');
  const old = previous[retry ? 1 : 0];
  if (old) {
    assert(number(old.id) < posted.id, 'Unexpected comment order');
    const target = 'repos/' + repo + '/issues/comments/' + old.id;
    const current = api([target]);
    assert(current.id === old.id && matches(current) && current.body === old.body, 'Previous verdict changed');
    api([target, '--method', 'DELETE']);
  }
  return posted;
}

module.exports = { render, validateStage, authorizePublication, publishVerdict };
if (require.main === module) main();
