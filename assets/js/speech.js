// Browser text-to-speech + clipboard controls. Configuration is read from a JSON <script>
// element, so user text is never interpolated into code.
(function () {
  var cfg = JSON.parse(document.getElementById('ss-config').textContent);
  var msg = document.getElementById('ss-msg');
  function say(m) { msg.textContent = m; }
  var synth = window.speechSynthesis;

  document.getElementById('ss-speak').onclick = function () {
    if (!synth) { say('Speech is not supported in this browser.'); return; }
    synth.cancel();
    var u = new SpeechSynthesisUtterance(cfg.text);
    u.rate = cfg.rate;
    if (cfg.lang) {
      u.lang = cfg.lang;
      var voices = synth.getVoices();
      for (var i = 0; i < voices.length; i++) { if (voices[i].lang === cfg.lang) { u.voice = voices[i]; break; } }
    }
    u.onend = function () { say(''); };
    u.onerror = function () { say('Speech failed. Check your device volume and voices.'); };
    synth.speak(u);
    say('Speaking...');
  };
  document.getElementById('ss-stop').onclick = function () { if (synth) synth.cancel(); say('Stopped.'); };
  document.getElementById('ss-copy').onclick = function () {
    function fallback() {
      var t = document.createElement('textarea'); t.value = cfg.text; document.body.appendChild(t); t.select();
      try { document.execCommand('copy'); say('Copied.'); } catch (e) { say('Copy is blocked by the browser.'); }
      document.body.removeChild(t);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(cfg.text).then(function () { say('Copied.'); }, fallback);
    } else { fallback(); }
  };
})();
