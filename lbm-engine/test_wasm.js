// Quick test to see if Wasm loads
importScripts('public/engine.js');

self.onmessage = function(e) {
  console.log('Worker received:', e.data);
  if (e.data === 'test') {
    console.log('Module object:', typeof Module);
    console.log('_init_engine:', typeof _init_engine);
    console.log('_set_boundary:', typeof _set_boundary);
    console.log('_get_ux_ptr:', typeof _get_ux_ptr);
    self.postMessage({ status: 'ok', exports: {
      init: typeof _init_engine,
      setBoundary: typeof _set_boundary,
      getUx: typeof _get_ux_ptr
    }});
  }
};
