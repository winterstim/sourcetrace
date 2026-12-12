(function () {
  function norm(text) {
    return String(text).toLowerCase().replace(/[\s_]+/g, " ").trim();
  }

  // Index page: #doc=<sha256>&field=<field> forwards to the document page.
  var params = new URLSearchParams(window.location.hash.slice(1));
  var doc = params.get("doc");
  var field = params.get("field");
  // Only a full SHA-256 document id may become part of a path.
  if (doc && field && /^[0-9a-f]{64}$/.test(doc)) {
    var anchor = encodeURIComponent("f-" + field.replace(/\s+/g, "_"));
    window.location.replace("docs/" + doc + ".html#" + anchor);
    return;
  }

  // Document page: find the row or box whose id or label matches, ignoring case and
  // accepting a field label such as "Total revenue" as well as the field path.
  function resolve() {
    var wanted = decodeURIComponent(window.location.hash.slice(1));
    if (!wanted || document.getElementById(wanted)) return;
    var key = norm(wanted.replace(/^f-/, "").replace(/~\d+$/, ""));
    var nodes = document.querySelectorAll("[id^='f-']");
    for (var i = 0; i < nodes.length; i++) {
      var id = nodes[i].id.replace(/^f-/, "").replace(/~\d+$/, "");
      var label = nodes[i].tagName.toLowerCase() === "tr" ? nodes[i].cells[0].textContent : "";
      if (norm(id) === key || (label && norm(label) === key)) {
        window.location.replace("#" + encodeURIComponent(nodes[i].id));
        return;
      }
    }
  }
  if (document.querySelector(".viewer")) {
    resolve();
    window.addEventListener("hashchange", resolve);
  }
})();
