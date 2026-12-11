(function () {
  var params = new URLSearchParams(window.location.hash.slice(1));
  var doc = params.get("doc");
  var field = params.get("field");
  // Only a full SHA-256 document id may become part of a path.
  if (doc && field && /^[0-9a-f]{64}$/.test(doc)) {
    var anchor = encodeURIComponent("f-" + field.replace(/\s+/g, "_"));
    window.location.replace("docs/" + doc + ".html#" + anchor);
  }
})();
