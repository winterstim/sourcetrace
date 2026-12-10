(function () {
  var params = new URLSearchParams(window.location.hash.slice(1));
  var doc = params.get("doc");
  var field = params.get("field");
  if (doc && field) {
    window.location.replace("docs/" + doc + ".html#f-" + field.replace(/\s+/g, "_"));
  }
})();
