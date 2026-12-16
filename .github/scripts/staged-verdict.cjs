const { execFileSync } = require('node:child_process');
const assert = require('node:assert/strict');
const fs = require('node:fs');

const repo = 'SemiAnalysisAI/InferenceX';
const appRepo = process.env.APP_REPO ?? 'SemiAnalysisAI/InferenceX-app';
function isPublisher(user) {
  return user?.id === 256449835 && user.login === 'butter-robot-infx';
}

function number(n) {
  assert(Number.isSafeInteger(n) && n > 0, 'Expected a positive integer');
  return n;
}

function parseReport({ pr, run, stage, workflow, body, mode }) {
  assert(['preview', 'test', 'publish'].includes(mode), 'Unknown publication mode');
  const input = {};
  for (const [key, value] of Object.entries({ pr, run, stage, workflow })) {
    assert(/^[1-9][0-9]*$/.test(value), 'Invalid ' + key);
    input[key] = number(Number(value));
  }
  assert(typeof body === 'string' && Buffer.byteLength(body) < 65000, 'Invalid comment size');
  const lines = body.split('\n');
  const tag = mode === 'test' ? 'butter-perf-test' : 'computer-verify';
  assert(lines.at(-1) === '<!-- ' + tag + ' run=' + run + ' -->', 'Wrong verdict marker');
  const skipped = 'Staged run verification skipped: run [' + run + '](https://github.com/' +
    repo + '/actions/runs/' + run + ') has no staged benchmark results, so there is nothing to check. ' +
    'This verification covers fixed-sequence and agentic runs.';
  assert((lines[0].startsWith('##') && lines[0].includes('Staged run verification:')) ||
    (lines[0] === skipped && lines.slice(1, -1).every(line => !line.trim())),
    'Invalid verdict heading or skip notice');
  return { ...input, body, mode };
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
  const input = parseReport(JSON.parse(fs.readFileSync(process.env.GITHUB_EVENT_PATH)).inputs);
  const { mode, body } = input;
  const path = 'repos/' + repo + '/issues/' + input.pr + '/comments';
  const comments = gh([path + '?per_page=100', '--paginate', '--slurp']).flat();
  validateStage(input, comments);
  if (mode === 'preview' || process.env.PREVIEW_ONLY === 'true') {
    console.log('Validated staged verdict for PR #' + input.pr);
    return;
  }
  authorizePublication(mode, input, process.env);
  console.log(publishVerdict(input, comments, body, gh).html_url);
}

function publishVerdict(input, comments, body, api) {
  assert(isPublisher(api(['user'])), 'Publisher identity mismatch');
  const marker = body.split('\n').at(-1);
  const matches = c => isPublisher(c.user) && c.body.trim().split('\n').at(-1) === marker;
  const previous = comments.filter(matches).sort((a, b) => b.id - a.id);
  // A retry after a failed cleanup must not create a third copy.
  const latest = previous[0];
  const retry = latest && latest.id > input.stage && latest.body === body;
  assert(previous.length <= (retry ? 2 : 1), 'Ambiguous previous verdict');
  const path = 'repos/' + repo + '/issues/' + input.pr + '/comments';
  const posted = retry ? latest : api([path, '--method', 'POST', '--input', '-'], { body });
  assert(isPublisher(posted.user) && posted.body === body &&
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

module.exports = { parseReport, validateStage, authorizePublication, publishVerdict };
if (require.main === module) main();
