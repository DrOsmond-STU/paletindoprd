/*
 * Runtime mini untuk menjalankan file .dc.html (mockup kanvas) sebagai situs statis.
 * Mendukung: {{path}}, <sc-for>, <sc-if>, <dc-import>, handler onClick/onChange,
 * class Component extends DCLogic { renderVals() } dengan state/setState.
 */
(function () {
  'use strict';

  // Layar mobile: pastikan viewport responsif.
  if (!document.querySelector('meta[name="viewport"]')) {
    var vp = document.createElement('meta');
    vp.name = 'viewport';
    vp.content = 'width=device-width, initial-scale=1';
    document.head.appendChild(vp);
  }
  var hide = document.createElement('style');
  hide.textContent = 'x-dc{display:none!important}';
  document.head.appendChild(hide);

  function DCLogic(props) {
    this.props = props || {};
    this.state = {};
  }
  DCLogic.prototype.setState = function (patch) {
    var u = typeof patch === 'function' ? patch(this.state, this.props) : patch;
    this.state = Object.assign({}, this.state, u);
    if (this.__rerender) this.__rerender();
  };
  DCLogic.prototype.forceUpdate = function () {
    if (this.__rerender) this.__rerender();
  };
  window.DCLogic = DCLogic;

  var HOLE = /\{\{\s*([^}]+?)\s*\}\}/g;
  var WHOLE = /^\s*\{\{\s*([^}]+?)\s*\}\}\s*$/;

  function transform(src) {
    return src
      .replace(/<sc-for\b/g, '<template data-sc="for"').replace(/<\/sc-for>/g, '</template>')
      .replace(/<sc-if\b/g, '<template data-sc="if"').replace(/<\/sc-if>/g, '</template>')
      .replace(/<dc-import\b/g, '<template data-sc="import"').replace(/<\/dc-import>/g, '</template>');
  }

  function parse(src) {
    var doc = new DOMParser().parseFromString(transform(src), 'text/html');
    var xdc = doc.querySelector('x-dc');
    if (!xdc) throw new Error('Elemen <x-dc> tidak ditemukan');
    var helmet = xdc.querySelector('helmet');
    var head = [];
    if (helmet) {
      head = Array.prototype.filter.call(helmet.childNodes, function (n) { return n.nodeType === 1; });
      helmet.parentNode.removeChild(helmet);
    }
    var sc = doc.querySelector('script[data-dc-script]');
    var Cls = null;
    if (sc) {
      Cls = new Function('DCLogic', sc.textContent + '\n;return typeof Component !== "undefined" ? Component : null;')(DCLogic);
    }
    if (!Cls) {
      Cls = function (p) { DCLogic.call(this, p); };
      Cls.prototype = Object.create(DCLogic.prototype);
      Cls.prototype.renderVals = function () { return {}; };
    }
    return { tpl: xdc, head: head, Cls: Cls };
  }

  var cache = {};
  function load(url) {
    if (!cache[url]) {
      cache[url] = fetch(url, { cache: 'no-cache' }).then(function (r) {
        if (!r.ok) throw new Error(url + ' → HTTP ' + r.status);
        return r.text();
      }).then(parse);
    }
    return cache[url];
  }

  var addedHead = {};
  function addHead(nodes) {
    nodes.forEach(function (n) {
      var k = n.outerHTML;
      if (addedHead[k]) return;
      addedHead[k] = true;
      document.head.appendChild(document.importNode(n, true));
    });
  }

  function lookup(expr, scope) {
    expr = expr.trim();
    if (expr === 'true') return true;
    if (expr === 'false') return false;
    if (expr === 'null') return null;
    if (/^-?\d+(\.\d+)?$/.test(expr)) return Number(expr);
    var q = expr.match(/^(['"])(.*)\1$/);
    if (q) return q[2];
    var parts = expr.split('.');
    var v = scope[parts[0]];
    for (var i = 1; i < parts.length; i++) {
      if (v == null) return undefined;
      v = v[parts[i]];
    }
    return v;
  }
  function interp(str, scope) {
    return str.replace(HOLE, function (_, e) {
      var v = lookup(e, scope);
      return v == null ? '' : String(v);
    });
  }
  function attrVal(n, name, scope) {
    var raw = n.getAttribute(name);
    if (raw == null) return undefined;
    var m = raw.match(WHOLE);
    return m ? lookup(m[1], scope) : (raw.indexOf('{{') >= 0 ? interp(raw, scope) : raw);
  }

  function walk(p, fn) {
    var kids = (p.tagName === 'TEMPLATE' ? p.content : p).children;
    for (var i = 0; i < kids.length; i++) { fn(kids[i]); walk(kids[i], fn); }
  }

  var defs = {};
  function preload(def) {
    var names = [];
    walk(def.tpl, function (el) {
      if (el.tagName === 'TEMPLATE' && el.getAttribute('data-sc') === 'import') {
        var nm = el.getAttribute('name');
        if (nm && !defs[nm] && names.indexOf(nm) < 0) names.push(nm);
      }
    });
    return Promise.all(names.map(function (nm) {
      return load(nm + '.dc.html').then(function (d) {
        defs[nm] = d;
        addHead(d.head);
        return preload(d);
      });
    }));
  }

  function renderChildren(src, scope, out, ctx) {
    var kids = src.tagName === 'TEMPLATE' ? src.content.childNodes : src.childNodes;
    for (var i = 0; i < kids.length; i++) renderNode(kids[i], scope, out, ctx);
  }

  function renderNode(n, scope, out, ctx) {
    if (n.nodeType === 3) {
      var t = n.nodeValue;
      out.appendChild(document.createTextNode(t.indexOf('{{') >= 0 ? interp(t, scope) : t));
      return;
    }
    if (n.nodeType !== 1) return;
    if (n.tagName === 'TEMPLATE' && n.getAttribute('data-sc')) {
      var kind = n.getAttribute('data-sc');
      if (kind === 'for') {
        var list = attrVal(n, 'list', scope) || [];
        var as = n.getAttribute('as') || 'item';
        for (var i = 0; i < list.length; i++) {
          var s = Object.create(scope);
          s[as] = list[i];
          s.$index = i;
          renderChildren(n, s, out, ctx);
        }
      } else if (kind === 'if') {
        if (attrVal(n, 'value', scope)) renderChildren(n, scope, out, ctx);
      } else if (kind === 'import') {
        mountChild(n, scope, out, ctx);
      }
      return;
    }
    if (n.tagName === 'SCRIPT') return;
    var html = n.namespaceURI === 'http://www.w3.org/1999/xhtml';
    var el = html ? document.createElement(n.localName) : document.createElementNS(n.namespaceURI, n.localName);
    var attrs = n.attributes;
    for (var j = 0; j < attrs.length; j++) {
      var name = attrs[j].name, val = attrs[j].value;
      if (name.indexOf('hint-') === 0) continue;
      var whole = val.match(WHOLE);
      if (name.indexOf('on') === 0 && whole) {
        var fn = lookup(whole[1], scope);
        if (typeof fn === 'function') el.addEventListener(name.slice(2).toLowerCase(), fn);
        continue;
      }
      if (val.indexOf('{{') >= 0) {
        if (whole) {
          var v = lookup(whole[1], scope);
          if (v === false || v == null) continue;
          val = v === true ? '' : String(v);
        } else {
          val = interp(val, scope);
        }
      }
      try { el.setAttributeNS(html ? null : attrs[j].namespaceURI, name, val); } catch (e) { /* abaikan atribut tak valid */ }
      if (name === 'value' && 'value' in el) el.value = val;
    }
    renderChildren(n, scope, el, ctx);
    out.appendChild(el);
  }

  function mountChild(n, scope, out, ctx) {
    var nm = n.getAttribute('name');
    var def = defs[nm];
    if (!def) return;
    var props = {};
    var attrs = n.attributes;
    for (var j = 0; j < attrs.length; j++) {
      var a = attrs[j];
      if (a.name === 'name' || a.name === 'data-sc' || a.name.indexOf('hint-') === 0) continue;
      var key = a.name.replace(/-([a-z])/g, function (_, c) { return c.toUpperCase(); });
      props[key] = attrVal(n, a.name, scope);
    }
    var host = document.createElement('div');
    host.style.display = 'contents';
    out.appendChild(host);
    var k = nm + '#' + (ctx.childIdx++);
    var inst = ctx.children[k];
    if (!inst) { inst = new def.Cls(props); ctx.children[k] = inst; } else { inst.props = props; }
    mountInstance(inst, def, host);
  }

  function mountInstance(inst, def, host) {
    var first = !inst.__ctx;
    var ctx = inst.__ctx || (inst.__ctx = { children: {}, childIdx: 0 });
    inst.__host = host;
    function draw() {
      ctx.childIdx = 0;
      var vals = (inst.renderVals && inst.renderVals()) || {};
      var frag = document.createDocumentFragment();
      renderChildren(def.tpl, vals, frag, ctx);
      while (inst.__host.firstChild) inst.__host.removeChild(inst.__host.firstChild);
      inst.__host.appendChild(frag);
    }
    inst.__rerender = function () {
      if (inst.__pending) return;
      inst.__pending = true;
      Promise.resolve().then(function () { inst.__pending = false; draw(); });
    };
    draw();
    if (first && typeof inst.componentDidMount === 'function') inst.componentDidMount();
  }

  function boot() {
    var live = document.querySelector('x-dc');
    var url = location.href.split('#')[0];
    load(url).then(function (main) {
      addHead(main.head);
      return preload(main).then(function () { return main; });
    }).then(function (main) {
      var host = document.createElement('div');
      host.style.display = 'contents';
      if (live) live.parentNode.replaceChild(host, live); else document.body.appendChild(host);
      mountInstance(new main.Cls({}), main, host);
    }).catch(function (err) {
      var box = document.createElement('pre');
      box.style.cssText = 'margin:24px;padding:16px;background:#FDECEA;color:#B42318;font:14px/1.5 system-ui;white-space:pre-wrap';
      box.textContent = 'Gagal memuat halaman: ' + (err && err.message ? err.message : err);
      document.body.appendChild(box);
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
