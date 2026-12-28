/* The script of every page: renews parts of it, hears from the bot, opens dialogs, switches the theme. */
(() => {
  // A part with data-renew="address" is loaded again every data-every seconds, and at once when the bot
  // sends news of a kind named in data-on.  With data-now it is also loaded when the page opens.
  const renew = async (id) => {
    const address = document.getElementById(id)?.dataset.renew;
    if (!address || document.hidden) return;
    const answer = await fetch(address).catch(() => null);
    if (!answer || !answer.ok || answer.redirected) return;
    const fresh = await answer.text(), old = document.getElementById(id);
    const sideways = old.querySelector('.desk-table-scroll')?.scrollLeft;
    old.outerHTML = fresh;
    const table = document.getElementById(id)?.querySelector('.desk-table-scroll');
    if (table && sideways) table.scrollLeft = sideways;
  };
  const parts = () => document.querySelectorAll('[data-renew]');
  parts().forEach(({id, dataset}) => {
    setInterval(() => renew(id), 1000 * dataset.every);
    if ('now' in dataset) renew(id);
  });
  document.addEventListener('visibilitychange', () => parts().forEach((part) => renew(part.id)));

  const status = document.getElementById('ws-status');
  const say = (label, tone) => { status.textContent = label; status.className = 'desk-badge tone-' + tone; };
  let heard = 0, tries = 0, leaving = false;
  const connect = () => {
    say('Connecting', 'neutral');
    const socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
    socket.onopen = () => { tries = 0; };
    socket.onmessage = (message) => {
      heard = Date.now();
      say('Connected', 'good');
      const {kind} = JSON.parse(message.data);
      parts().forEach((part) => { if (part.dataset.on.split(',').includes(kind)) renew(part.id); });
    };
    socket.onclose = ({code}) => {
      if (leaving) return;
      if (code === 4401) { say('Sign-in expired', 'bad'); return; }
      say('Reconnecting', 'warn');
      setTimeout(connect, Math.min(30000, 1000 * 2 ** tries++));
    };
  };
  addEventListener('beforeunload', () => { leaving = true; });
  // The bot sends a sign of life every 15 seconds.
  setInterval(() => { if (status.textContent === 'Connected' && Date.now() - heard > 45000) say('Idle', 'warn'); }, 10000);
  connect();

  // A button with data-open="id" opens that dialog.  Its other data values go into the fields of the same
  // name, and into the places with data-text="name".
  document.addEventListener('click', ({target}) => {
    const button = target.closest('[data-open]');
    if (!button) return;
    const dialog = document.getElementById(button.dataset.open);
    dialog.querySelector('form').reset();
    dialog.querySelector('[role=alert]').textContent = '';
    for (const [name, value] of Object.entries(button.dataset)) {
      dialog.querySelectorAll(`input[name="${name}"]`).forEach((field) => { field.value = value; });
      dialog.querySelectorAll(`[data-text="${name}"]`).forEach((place) => { place.textContent = value; });
    }
    dialog.showModal();
  });
  // Its form goes to data-send.  Then the page loads again, or the dialog says what went wrong.
  document.addEventListener('submit', async (event) => {
    const dialog = event.target.closest('dialog[data-send]'), button = event.submitter;
    if (!dialog || button.value !== 'ok') return;
    event.preventDefault();
    button.disabled = true;
    const answer = await fetch(dialog.dataset.send, {method: 'POST', body: new URLSearchParams(new FormData(event.target))}).catch(() => null);
    if (answer?.ok) { location.reload(); return; }
    const said = answer ? (await answer.json().catch(() => ({}))).message || 'That did not work.' : 'No connection.';
    dialog.querySelector('[role=alert]').textContent = said;
    button.disabled = false;
  });

  document.getElementById('theme-toggle').addEventListener('click', () => {
    const light = document.documentElement.classList.toggle('theme-light');
    try { localStorage.setItem('hlbot-theme', light ? 'light' : 'dark'); } catch { /* The browser keeps nothing: the next page is dark again. */ }
  });
})();
