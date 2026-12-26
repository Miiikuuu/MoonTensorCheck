// SPDX-License-Identifier: Apache-2.0
// Appended only to an isolated test page. No WebDriver or network required.
(() => {
  const check = (value, msg) => { if (!value) throw new Error(msg); };
  const get = id => document.getElementById(id);
  const details = get('details');
  const buttons = document.querySelectorAll('.node');
  try {
    check(window.innerWidth === 480 && window.innerHeight === 750, 'test viewport size');
    check(buttons.length === 4, 'one node per layer');
    check(get('links').querySelectorAll('path').length === 1, 'no ambiguous links');
    check(!get('unexpected'), 'model text parsed as markup');
    check(details.textContent.includes('Unmatched tensors (1)'), 'unmatched name missing');
    check(details.textContent.includes('unused'), 'wrong unmatched name');
    check(details.textContent.includes('Multiple producers'), 'ambiguous link not reported');
    check(details.querySelector('progress').value === 3, 'port count');
    details.querySelector('button.alert').click();
    check(get('filter').value === 'warning', 'warning navigation');
    check(get('count').textContent === '2 results', 'nonfinite layer count');
    check(details.textContent.includes('NaN'), 'missing NaN');
    check(details.textContent.includes('No measurement'), 'unmeasured input');
    check(get('links').querySelector('.hot'), 'edge highlight');
    details.querySelector('.link').click();
    check(details.querySelector('h2').textContent === 'winner', 'consumer link');
    check(details.textContent.includes('Empty tensor'), 'empty data');
    details.querySelector('.link').click();
    check(buttons[0].getAttribute('aria-pressed') === 'true', 'producer link');
    get('filter').value = 'missing';
    get('filter').dispatchEvent(new Event('change'));
    check(get('count').textContent === '3 results', 'missing data');
    get('reset').click();
    const search = get('search');
    search.value = 'ScOrEs';
    search.dispatchEvent(new Event('input'));
    check(get('count').textContent === '2 results', 'tensor search');
    search.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', shiftKey: true}));
    check(details.querySelector('h2').textContent === 'winner', 'reverse navigation');
    get('next').click();
    check(buttons[0].getAttribute('aria-pressed') === 'true', 'cycle results');
    const original = get('zoom').textContent;
    get('in').click();
    check(get('zoom').textContent !== original, 'zoom');
    get('reset').click();
    check(get('zoom').textContent === original && !search.value, 'reset');
    for (const direction of ['out', 'in', 'out']) {
      for (let i = 0; i < 8; i++) get(direction).click();
      window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}));
      check(get('zoom').textContent === original, 'fit changed after ' + direction);
      check(get('pane').scrollLeft === 0 && get('pane').scrollTop === 0, 'scroll reset');
    }
    check(document.body.scrollWidth <= window.innerWidth, 'viewport overflow');
    document.body.dataset.check = 'passed';
  } catch (error) {
    document.body.dataset.check = 'failed ' + error.message;
  }
})();
