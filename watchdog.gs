/**
 * watchdog.gs - tells you on Telegram when the background worker STOPS.
 * Runs inside Google (free, independent of your Oracle server), so it still works if the server dies.
 *
 * SETUP (about 5 minutes):
 *  1. Open the Google Sheet the worker writes to -> Extensions -> Apps Script.
 *  2. Delete the sample code, paste this whole file, and save.
 *  3. Left menu: Project Settings (gear) -> Script properties -> add:
 *        TELEGRAM_BOT_TOKEN = your bot token
 *        TELEGRAM_CHAT_ID   = your chat or group id (one id)
 *  4. Left menu: Triggers (clock icon) -> Add trigger -> function: checkWorker,
 *     event source: Time-driven -> Minutes timer -> Every 10 minutes.
 *  5. Run checkWorker once by hand and approve the permissions.
 *
 * The worker updates its "heartbeat" tab every 10 minutes while scanning and every 5 minutes while
 * the market is closed, so no update for STALE_MINUTES means it is not running.
 */
var STALE_MINUTES = 25;      // alert after this long without a heartbeat
var REMIND_HOURS = 3;        // repeat the warning every N hours while it stays down

function checkWorker() {
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName('heartbeat');
  var props = PropertiesService.getScriptProperties();
  if (!sheet) { return notifyOnce_(props, 'no_sheet', 'Watchdog: there is no "heartbeat" tab in the Google Sheet yet.'); }

  var seen = null;
  sheet.getDataRange().getValues().forEach(function (row) {
    if (row[0] === 'time') { try { seen = JSON.parse(row[1]); } catch (e) { seen = String(row[1]); } }
  });
  if (!seen) { return notifyOnce_(props, 'no_time', 'Watchdog: the heartbeat tab has no time value.'); }

  // Heartbeat times are written as Indian time, e.g. "2026-12-24 11:27:14"
  var last = new Date(String(seen).replace(' ', 'T') + '+05:30');
  var ageMin = (new Date().getTime() - last.getTime()) / 60000;
  var wasDown = props.getProperty('down') === '1';

  if (ageMin > STALE_MINUTES) {
    var lastReminder = Number(props.getProperty('reminded') || 0);
    var due = !wasDown || (new Date().getTime() - lastReminder) > REMIND_HOURS * 3600000;
    if (due) {
      send_('🛑 Worker STOPPED: no heartbeat for ' + Math.round(ageMin) + ' minutes (last seen ' + seen + ' IST). ' +
            'Check the server: systemctl status worker');
      props.setProperty('reminded', String(new Date().getTime()));
    }
    props.setProperty('down', '1');
  } else if (wasDown) {
    send_('✅ Worker is running again (last seen ' + seen + ' IST).');
    props.setProperty('down', '0');
  }
}

function notifyOnce_(props, key, text) {
  if (props.getProperty('warn_' + key) !== '1') { send_(text); props.setProperty('warn_' + key, '1'); }
}

function send_(text) {
  var p = PropertiesService.getScriptProperties();
  UrlFetchApp.fetch('https://api.telegram.org/bot' + p.getProperty('TELEGRAM_BOT_TOKEN') + '/sendMessage', {
    method: 'post',
    payload: { chat_id: p.getProperty('TELEGRAM_CHAT_ID'), text: text },
    muteHttpExceptions: true
  });
}
