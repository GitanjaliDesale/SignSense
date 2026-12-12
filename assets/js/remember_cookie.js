// Sets or clears the "remember me" cookie. The value is an opaque random token; only its
// hash is stored server-side, and it is revoked on logout.
(function () {
  var cfg = JSON.parse(document.getElementById('ss-config').textContent);
  var secure = location.protocol === 'https:' ? '; Secure' : '';
  if (cfg.action === 'set') {
    document.cookie = cfg.name + '=' + encodeURIComponent(cfg.token) + '; max-age=' + cfg.max_age +
      '; path=/; SameSite=Strict' + secure;
  } else {
    document.cookie = cfg.name + '=; max-age=0; path=/; SameSite=Strict' + secure;
  }
})();
