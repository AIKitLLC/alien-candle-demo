// Match UTF-16 code units just like String.includes, including split
// surrogate pairs. Most chat templates have only two short delimiters.
export function createStopMatcher(strings) {
  const patterns = strings.filter(Boolean);
  if (!patterns.length) return null;
  if (patterns.length <= 4 && patterns.every(s => s.length <= 32)) {
    const keep = Math.max(...patterns.map(s => s.length)) - 1;
    let tail = '';
    return text => {
      const window = tail + text;
      for (const pattern of patterns) {
        if (window.includes(pattern)) return true;
      }
      tail = keep ? window.slice(-keep) : '';
      return false;
    };
  }
  if (patterns.length <= 4) {
    const matchers = patterns.map(singleStop);
    return text => {
      for (const match of matchers) if (match(text)) return true;
      return false;
    };
  }
  return buildStopAutomaton(patterns);
}

// Long, sparse delimiters need only a compact KMP prefix table per string.
function singleStop(pattern) {
  const links = pattern.length <= 65536
    ? new Uint16Array(pattern.length) : new Uint32Array(pattern.length);
  function advance(k, c) {
    while (k && pattern[k] !== c) k = links[k - 1];
    return pattern[k] === c ? k + 1 : 0;
  }
  for (let i = 1; i < pattern.length; i++) links[i] = advance(links[i - 1], pattern[i]);
  let k = 0;
  return text => {
    for (let i = 0; i < text.length; i++) {
      k = advance(k, text[i]);
      if (k === pattern.length) return true;
    }
    return false;
  };
}

// Sparse Aho-Corasick. Propagate only the terminal bit, not output lists.
function buildStopAutomaton(patterns) {
  const root = { next: new Map(), stop: false };
  for (const pattern of patterns) {
    let node = root;
    for (let i = 0; i < pattern.length; i++) {
      const c = pattern[i];
      let child = node.next.get(c);
      if (!child) {
        child = { next: new Map(), stop: false };
        node.next.set(c, child);
      }
      node = child;
    }
    node.stop = true;
  }
  function advance(state, c) {
    while (state !== root && !state.next.has(c)) state = state.fail;
    return state.next.get(c) || root;
  }
  const queue = [...root.next.values()];
  for (const child of queue) child.fail = root;
  for (let head = 0; head < queue.length; head++) {
    const node = queue[head];
    for (const [c, child] of node.next) {
      child.fail = advance(node.fail, c);
      child.stop ||= child.fail.stop;
      queue.push(child);
    }
  }
  let state = root;
  return text => {
    for (let i = 0; i < text.length; i++) {
      state = advance(state, text[i]);
      if (state.stop) return true;
    }
    return false;
  };
}
