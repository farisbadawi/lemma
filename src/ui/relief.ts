// A sunlit relief of any function z = f(x, y), drawn with WebGL2 and no library.
// Heights, slopes and open-sky light are computed here; the sun, its shadows and the engraved
// contour lines are computed per pixel, so the sun can move and one landscape can reshape into another.

export type V3 = [number, number, number]
export type Dom = [number, number, number, number]
export type Field = { f: (x: number, y: number) => number; dom: Dom; nx: number; ny: number }
/** Colours are sRGB hex. `sun` points towards the sun. */
export type Look = { ramp: string[]; sky: string; sun: V3; light: string; power: number; fill: string; fillPower: number; line: string; lineAlpha: number }
export type Cam = { at: V3; yaw: number; tilt: number; dist: number; fov: number; shift?: [number, number] }
/** `straight` joins the points directly: right for big discrete steps, where a curve would invent places the method never visited. */
export type Cord = { pts: number[][]; color: string; radius: number; straight?: boolean }
export type Ball = { p: [number, number]; color: string; r: number }

const hex = (h: string): V3 => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) as V3
const lin = (h: string): V3 => hex(h).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)) as V3
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const unit = (a: V3): V3 => {
  const n = Math.hypot(...a) || 1
  return [a[0] / n, a[1] / n, a[2] / n]
}

const COMMON = `#version 300 es
precision highp float;
uniform sampler2D A, B;
uniform float morph, step_, zlo, zhi, lineAlpha, power, fillPower, fog0, fog1;
uniform vec4 dom, balls[3];
uniform vec2 res;
uniform vec3 eye, L, light, fill, sky, line, ramp[6];
vec4 S(vec2 p){
  vec2 u = clamp((p - dom.xz) / (dom.yw - dom.xz), 0., 1.) * (res - 1.) / res + .5 / res;
  return mix(textureLod(A, u, 0.), textureLod(B, u, 0.), morph);
}
vec3 tint(float h){
  float t = clamp((h - zlo) / (zhi - zlo), 0., 1.) * 5.;
  int i = int(min(floor(t), 4.));
  return mix(ramp[i], ramp[i + 1], smoothstep(0., 1., t - float(i)));
}
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float sunlit(vec3 p, float jit){
  float s = 1., t = .02 + .02 * jit;
  for (int i = 0; i < 60; i++) {
    vec3 q = p + L * t;
    if (q.z > zhi + .02 || q.x < dom.x || q.x > dom.y || q.y < dom.z || q.y > dom.w) break;
    float d = q.z - S(q.xy).r;
    s = min(s, .5 + 9. * d / t);
    if (s < 0.) break;
    t += clamp(d * .6, .016, .3);
  }
  s = clamp(s, 0., 1.);
  return s * s * (3. - 2. * s);
}
vec3 show(vec3 c){ c = 1. - exp(-c * 1.9); return pow(c, vec3(1. / 2.2)); }
vec3 haze(vec3 c, vec3 p){ float d = length(p - eye); return mix(c, sky, smoothstep(fog0, fog1, d)); }
`
const LAND_V = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a;
uniform sampler2D A, B; uniform float morph; uniform vec4 dom; uniform vec2 res; uniform mat4 VP;
out vec3 wp;
void main(){
  vec2 u = a * (res - 1.) / res + .5 / res;
  float h = mix(textureLod(A, u, 0.).r, textureLod(B, u, 0.).r, morph);
  wp = vec3(mix(dom.xz, dom.yw, a), h);
  gl_Position = VP * vec4(wp, 1.);
}`
const LAND_F = `${COMMON}
in vec3 wp; out vec4 o; uniform float ring;
float rule(float v, float w, float px){ return 1. - smoothstep(px - .5, px + .7, abs(fract(v - .5) - .5) / w); }
void main(){
  vec4 s = S(wp.xy);
  vec3 n = normalize(vec3(-s.g, -s.b, 1.));
  float jit = hash(gl_FragCoord.xy);
  float nl = max(dot(n, L), 0.), sh = nl > 0. ? sunlit(wp + n * .012, jit) : 0., ao = s.a;
  for (int i = 0; i < 3; i++) if (balls[i].w > 0.) {
    vec3 c = balls[i].xyz - wp; float r = balls[i].w, along = dot(c, L), d2 = dot(c, c);
    if (along > 0.) sh *= smoothstep(r * .72, r * 1.3, sqrt(max(d2 - along * along, 0.)));
    ao *= 1. - .75 * min(1., r * r / d2) * step(0., 1.);
  }
  vec3 base = tint(s.r);
  float v = s.r / step_, w = max((abs(dot(s.gb, dFdx(wp.xy))) + abs(dot(s.gb, dFdy(wp.xy)))) / step_, 1e-5);
  float ink = max(rule(v, w, .55) * .55 * (1. - smoothstep(.25, .6, w)), rule(v / 5., w / 5., .95) * (1. - smoothstep(.9, 2.2, w)));
  ink *= smoothstep(.004, .03, length(s.gb)); // level ground has no contour, only rounding noise
  base = mix(base, line, ink * lineAlpha);
  vec3 c = base * (light * power * nl * sh + fill * fillPower * ao * (.55 + .45 * n.z) + base * .10 * ao * (1. - n.z));
  c = show(c) + (jit - .5) * .012;
  if (ring > -90.) { float q = abs(s.r - ring) / max(fwidth(s.r), 1e-5); c = mix(c, vec3(1.), (1. - smoothstep(1.1, 2.3, q)) * .95); }
  o = vec4(haze(c, wp), 1.);
}`
const SOLID_V = `#version 300 es
precision highp float;
layout(location = 0) in vec3 p; layout(location = 1) in vec3 nn;
uniform mat4 VP; uniform vec4 place;
out vec3 wp, nr;
void main(){ wp = p * place.w + place.xyz; nr = nn; gl_Position = VP * vec4(wp, 1.); }`
const SOLID_F = `${COMMON}
in vec3 wp, nr; out vec4 o; uniform vec3 color; uniform float gloss;
void main(){
  vec3 n = normalize(nr), v = normalize(eye - wp), h = normalize(L + v);
  float nl = max(dot(n, L), 0.), sh = sunlit(wp + n * .02, .5);
  vec4 g = S(wp.xy);
  float fres = pow(1. - max(dot(n, v), 0.), 4.);
  vec3 ground = tint(g.r) * (.25 + .5 * sh);
  vec3 c = color * (light * power * nl * sh + fill * fillPower * (.6 + .4 * n.z) + ground * max(-n.z, 0.) * .6) + color * .10;
  c += gloss * light * power * sh * (pow(max(dot(n, h), 0.), 160.) * 1.6 + pow(max(dot(n, h), 0.), 18.) * .07);
  c += gloss * fres * fill * .55;
  o = vec4(haze(show(c), wp), 1.);
}`
// The cut sides of a free-standing block: contour levels carry on as strata.
const SIDE_V = `#version 300 es
precision highp float;
layout(location = 0) in vec4 e; // u, v, top or bottom, side
uniform sampler2D A, B; uniform float morph, floor_; uniform vec4 dom; uniform vec2 res; uniform mat4 VP;
out vec3 wp; flat out int side;
void main(){
  vec2 u = e.xy * (res - 1.) / res + .5 / res;
  float h = mix(textureLod(A, u, 0.).r, textureLod(B, u, 0.).r, morph);
  wp = vec3(mix(dom.xz, dom.yw, e.xy), mix(floor_, h, e.z)); side = int(e.w);
  gl_Position = VP * vec4(wp, 1.);
}`
const SIDE_F = `${COMMON}
in vec3 wp; flat in int side; out vec4 o; uniform float floor_;
void main(){
  vec3 n = side == 0 ? vec3(0., -1., 0.) : side == 1 ? vec3(1., 0., 0.) : side == 2 ? vec3(0., 1., 0.) : vec3(-1., 0., 0.);
  float nl = max(dot(n, L), 0.);
  vec3 base = mix(tint(wp.z), tint(zlo + .5 * (zhi - zlo)), .25);
  float v = wp.z / step_, w = max(fwidth(v), 1e-5);
  float ink = (1. - smoothstep(.1, 1.2, abs(fract(v - .5) - .5) / w)) * .5 * step(zlo - .001, wp.z);
  base = mix(base, line, ink * lineAlpha);
  float low = clamp((wp.z - floor_) / (.35 * (zhi - floor_)), 0., 1.);
  vec3 c = base * (light * power * nl * .9 + fill * fillPower * mix(.5, .85, low));
  o = vec4(show(c), 1.);
}`
const FLOOR_V = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a; uniform mat4 VP; uniform vec4 dom; uniform float floor_;
out vec2 q;
void main(){ q = (a * 2. - 1.) * 1.9; vec2 c = .5 * (dom.xz + dom.yw), h = .5 * (dom.yw - dom.xz); gl_Position = VP * vec4(c + q * h, floor_, 1.); }`
const FLOOR_F = `#version 300 es
precision highp float;
in vec2 q; out vec4 o; uniform vec2 lean; uniform float dark;
float box(vec2 p, float soft){ vec2 d = abs(p) - 1. + soft * .35; return 1. - smoothstep(0., soft, length(max(d, 0.)) + min(max(d.x, d.y), 0.)); }
void main(){
  float s = 0.; for (int i = 0; i < 8; i++) { float k = float(i) / 7.; s += box(q - lean * k, .12 + .5 * k); }
  float edge = 1. - smoothstep(1.25, 1.85, length(q));
  o = vec4(0., 0., 0., (s / 8. * .55 + box(q, .1) * .35) * dark * edge);
}`

function mesh(nx: number, ny: number) {
  const p = new Float32Array((nx + 1) * (ny + 1) * 2)
  const ix = new Uint32Array(nx * ny * 6)
  let k = 0
  for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) ((p[k++] = i / nx), (p[k++] = j / ny))
  k = 0
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const a = j * (nx + 1) + i
      ix.set([a, a + 1, a + nx + 2, a, a + nx + 2, a + nx + 1], k)
      k += 6
    }
  return { p, ix }
}
function sphere(U = 40, V = 24) {
  const p: number[] = []
  const ix: number[] = []
  for (let j = 0; j <= V; j++)
    for (let i = 0; i <= U; i++) {
      const [a, b] = [(i / U) * 2 * Math.PI, (j / V) * Math.PI]
      const q = [Math.cos(a) * Math.sin(b), Math.sin(a) * Math.sin(b), Math.cos(b)]
      p.push(...q, ...q)
      if (i < U && j < V) {
        const c = j * (U + 1) + i
        ix.push(c, c + U + 1, c + 1, c + 1, c + U + 1, c + U + 2)
      }
    }
  return { p: new Float32Array(p), ix: new Uint32Array(ix) }
}

// Where to look for hills that block the sky: eight directions, six distances (in grid cells).
const LOOKS_AT = [[1, 0], [0.7, 0.7], [0, 1], [-0.7, 0.7], [-1, 0], [-0.7, -0.7], [0, -1], [0.7, -0.7]].map(([u, v]) => [1, 2, 4, 7, 12, 19].map((r) => [Math.round(u * r), Math.round(v * r)]))

/** Height, slope in x and y, and how much open sky each point sees. */
export function bake({ f, dom, nx, ny }: Field, zs: number) {
  const z = new Float32Array(nx * ny)
  const [dx, dy] = [(dom[1] - dom[0]) / (nx - 1), (dom[3] - dom[2]) / (ny - 1)]
  let [lo, hi] = [Infinity, -Infinity]
  for (let j = 0, k = 0; j < ny; j++)
    for (let i = 0; i < nx; i++, k++) {
      const v = f(dom[0] + i * dx, dom[2] + j * dy) * zs
      z[k] = Number.isFinite(v) ? v : 0
      if (z[k] < lo) lo = z[k]
      if (z[k] > hi) hi = z[k]
    }
  // On a big landscape open sky changes gently, so it is worked out on a coarser grid and blended in between. Without this the page freezes while it loads.
  const s = nx > 400 ? 4 : 1
  const [mx, my] = [Math.ceil((nx - 1) / s) + 1, Math.ceil((ny - 1) / s) + 1]
  const open = new Float32Array(mx * my)
  const [ox, oy, near] = [new Int32Array(48), new Int32Array(48), new Float64Array(48)]
  LOOKS_AT.flat().forEach(([a, b], q) => ((ox[q] = a), (oy[q] = b), (near[q] = 1 / Math.hypot(a * dx, b * dy))))
  for (let m = 0; m < my; m++) {
    const j = Math.min(ny - 1, m * s)
    for (let l = 0; l < mx; l++) {
      const i = Math.min(nx - 1, l * s)
      const h = z[j * nx + i]
      let sum = 0
      for (let q = 0; q < 48; ) {
        let top = 0
        for (const end = q + 6; q < end; q++) {
          let [a, b] = [i + ox[q], j + oy[q]]
          a = a < 0 ? 0 : a >= nx ? nx - 1 : a
          b = b < 0 ? 0 : b >= ny ? ny - 1 : b
          const g = (z[b * nx + a] - h) * near[q]
          if (g > top) top = g
        }
        sum += 1 - top / Math.sqrt(1 + top * top)
      }
      open[m * mx + l] = sum / 8
    }
  }
  const out = new Float32Array(nx * ny * 4)
  for (let j = 0, k = 0; j < ny; j++) {
    const [up, dn] = [j < ny - 1 ? j + 1 : j, j > 0 ? j - 1 : j]
    const m = Math.min(my - 2, Math.floor(j / s))
    const y0 = m * s
    const v = (j - y0) / (Math.min(ny - 1, y0 + s) - y0)
    for (let i = 0; i < nx; i++, k += 4) {
      const [rt, lf] = [i < nx - 1 ? i + 1 : i, i > 0 ? i - 1 : i]
      const l = Math.min(mx - 2, (i / s) | 0)
      const x0 = l * s
      const u = (i - x0) / (Math.min(nx - 1, x0 + s) - x0)
      const c = m * mx + l
      out[k] = z[j * nx + i]
      out[k + 1] = (z[j * nx + rt] - z[j * nx + lf]) / ((rt - lf) * dx)
      out[k + 2] = (z[up * nx + i] - z[dn * nx + i]) / ((up - dn) * dy)
      out[k + 3] = (1 - v) * ((1 - u) * open[c] + u * open[c + 1]) + v * ((1 - u) * open[c + mx] + u * open[c + mx + 1])
    }
  }
  return { data: out, lo, hi }
}

/** A smooth curve through the points a path visits; `t` counts in steps. */
export function along(pts: number[][], t: number, straight = false): [number, number] {
  const n = pts.length - 1
  const i = Math.max(0, Math.min(n - 1, Math.floor(t)))
  if (n < 1) return [pts[0][0], pts[0][1]]
  const k = Math.max(0, Math.min(1, t - i))
  if (straight) return [0, 1].map((q) => pts[i][q] + k * (pts[i + 1][q] - pts[i][q])) as [number, number]
  const [a, b, c, d] = [pts[Math.max(0, i - 1)], pts[i], pts[i + 1], pts[Math.min(n, i + 2)]]
  return [0, 1].map((q) => b[q] + 0.5 * k * (c[q] - a[q] + k * (2 * a[q] - 5 * b[q] + 4 * c[q] - d[q] + k * (3 * (b[q] - c[q]) + d[q] - a[q])))) as [number, number]
}

const SUB = 5
const SIDES = 7
type Opts = { zs: number; step: number; block?: boolean; meshN: [number, number]; fog?: [number, number]; range?: [number, number] }

/** Null when the device cannot draw it, so a page always has the choice to go without. */
export function createRelief(canvas: HTMLCanvasElement, o: Opts) {
  try {
    return build(canvas, o)
  } catch (e) {
    console.warn(e)
    return null
  }
}
function build(canvas: HTMLCanvasElement, o: Opts) {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: true, powerPreference: 'high-performance' })
  if (!gl) return null
  const fine = !!gl.getExtension('OES_texture_float_linear')
  const program = (v: string, f: string) => {
    const p = gl.createProgram()!
    for (const [t, src] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]] as const) {
      const s = gl.createShader(t)!
      gl.shaderSource(s, src)
      gl.compileShader(s)
      gl.attachShader(p, s)
    }
    gl.linkProgram(p)
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error('relief shader: ' + gl.getAttachedShaders(p)!.map((s) => gl.getShaderInfoLog(s)).join(' '))
    const seen = new Map<string, WebGLUniformLocation | null>()
    return { p, at: (n: string) => (seen.has(n) ? seen.get(n)! : (seen.set(n, gl.getUniformLocation(p, n)), seen.get(n)!)) }
  }
  const vao = (data: Float32Array, ix: Uint32Array | null, sizes: number[], usage: number = gl.STATIC_DRAW) => {
    const a = gl.createVertexArray()!
    const b = gl.createBuffer()!
    gl.bindVertexArray(a)
    gl.bindBuffer(gl.ARRAY_BUFFER, b)
    gl.bufferData(gl.ARRAY_BUFFER, data, usage)
    const stride = sizes.reduce((x, y) => x + y, 0) * 4
    let off = 0
    sizes.forEach((n, i) => {
      gl.enableVertexAttribArray(i)
      gl.vertexAttribPointer(i, n, gl.FLOAT, false, stride, off)
      off += n * 4
    })
    const e = ix && gl.createBuffer()
    if (ix) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e)
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ix, usage)
    }
    gl.bindVertexArray(null)
    return { a, n: ix ? ix.length : data.length / (stride / 4), free: () => (gl.deleteVertexArray(a), gl.deleteBuffer(b), e && gl.deleteBuffer(e)) }
  }
  const land = program(LAND_V, LAND_F)
  const solid = program(SOLID_V, SOLID_F)
  const side = o.block ? program(SIDE_V, SIDE_F) : null
  const floor = o.block ? program(FLOOR_V, FLOOR_F) : null
  const g = mesh(...o.meshN)
  const gridVao = vao(g.p, g.ix, [2])
  const ball = sphere()
  const ballVao = vao(ball.p, ball.ix, [3, 3])
  let sideVao: ReturnType<typeof vao> | null = null
  if (o.block) {
    const v: number[] = []
    const n = o.meshN[0]
    const edge = [(t: number) => [t, 0], (t: number) => [1, t], (t: number) => [1 - t, 1], (t: number) => [0, 1 - t]]
    edge.forEach((e, s) => {
      for (let i = 0; i < n; i++) {
        const [a, b] = [e(i / n), e((i + 1) / n)]
        for (const [q, k] of [[a, 0], [b, 0], [b, 1], [a, 0], [b, 1], [a, 1]] as [number[], number][]) v.push(q[0], q[1], k, s)
      }
    })
    sideVao = vao(new Float32Array(v), null, [4])
  }
  const quad = o.block ? vao(new Float32Array([0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1]), null, [2]) : null

  type Tex = { t: WebGLTexture; lo: number; hi: number; nx: number; ny: number }
  const upload = (d: ReturnType<typeof bake>, nx: number, ny: number): Tex => {
    const t = gl.createTexture()!
    gl.bindTexture(gl.TEXTURE_2D, t)
    gl.texImage2D(gl.TEXTURE_2D, 0, fine ? gl.RGBA32F : gl.RGBA16F, nx, ny, 0, gl.RGBA, gl.FLOAT, d.data)
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v)
    return { t, lo: d.lo, hi: d.hi, nx, ny }
  }
  let from: Tex | null = null
  let to: Tex | null = null
  let field: Field | null = null
  let morph = 1
  let cords: { v: ReturnType<typeof vao>; color: V3; upto: number }[] = []
  let cam: { eye: V3; VP: Float32Array; right: V3; up: V3; fwd: V3; tan: number; aspect: number; shift: [number, number] } | null = null

  const height = (x: number, y: number) => (field ? field.f(x, y) * o.zs : 0)
  const normal = (x: number, y: number): V3 => {
    const e = 0.004
    return unit([-(height(x + e, y) - height(x - e, y)) / (2 * e), -(height(x, y + e) - height(x, y - e)) / (2 * e), 1])
  }

  return {
    height,
    /** Swap in a new landscape. With `keep`, the old one stays underneath so the two can be blended with `morph`. */
    setField(f: Field, keep = false) {
      const next = upload(bake(f, o.zs), f.nx, f.ny)
      if (from && from !== to) gl.deleteTexture(from.t)
      from = keep && to ? to : next
      if (!keep && to) gl.deleteTexture(to.t)
      to = next
      field = f
      morph = keep ? 0 : 1
    },
    setMorph: (t: number) => void (morph = t),
    setCords(list: Cord[]) {
      cords.forEach((c) => c.v.free())
      cords = list.map(({ pts, color, radius, straight }) => {
        const n = Math.max(1, (pts.length - 1) * SUB)
        const v = new Float32Array((n + 1) * SIDES * 6)
        const ix = new Uint32Array(n * SIDES * 6)
        let was: V3 = [1, 0, 0]
        for (let i = 0; i <= n; i++) {
          const [x, y] = along(pts, i / SUB, straight)
          const [a, b] = [along(pts, Math.max(0, i / SUB - 0.1), straight), along(pts, Math.min(pts.length - 1, i / SUB + 0.1), straight)]
          const up = normal(x, y)
          const t: V3 = [b[0] - a[0], b[1] - a[1], height(b[0], b[1]) - height(a[0], a[1])]
          if (Math.hypot(...t) > 1e-7) was = unit(t)
          const s = unit(cross(was, up))
          for (let k = 0; k < SIDES; k++) {
            const [c, q] = [Math.cos((k / SIDES) * 2 * Math.PI), Math.sin((k / SIDES) * 2 * Math.PI)]
            const m: V3 = [s[0] * c + up[0] * q, s[1] * c + up[1] * q, s[2] * c + up[2] * q]
            v.set([x + m[0] * radius + up[0] * radius * 0.5, y + m[1] * radius + up[1] * radius * 0.5, height(x, y) + m[2] * radius + up[2] * radius * 0.5, ...m], (i * SIDES + k) * 6)
            if (i < n) {
              const [p, r] = [i * SIDES + k, i * SIDES + ((k + 1) % SIDES)]
              ix.set([p, r, p + SIDES, r, r + SIDES, p + SIDES], (i * SIDES + k) * 6)
            }
          }
        }
        return { v: vao(v, ix, [3, 3]), color: lin(color), upto: n }
      })
    },
    /** How much of each cord to show, in steps. */
    reveal: (t: number) => cords.forEach((c) => (c.upto = Math.min(c.v.n / 6 / SIDES, Math.round(t * SUB)))),
    /** Where a screen point (CSS pixels) meets the ground. */
    pick(px: number, py: number): [number, number] | null {
      if (!cam || !field) return null
      const [w, h] = [canvas.clientWidth, canvas.clientHeight]
      const [u, v] = [((px / w) * 2 - 1 - cam.shift[0]) * cam.tan * cam.aspect, (1 - (py / h) * 2 - cam.shift[1]) * cam.tan]
      const d = unit([0, 1, 2].map((i) => cam!.fwd[i] + cam!.right[i] * u + cam!.up[i] * v) as V3)
      const [x0, x1, y0, y1] = field.dom
      let last = 0
      for (let t = 0.5; t < 60; t += 0.04) {
        const p = [0, 1, 2].map((i) => cam!.eye[i] + d[i] * t)
        if (p[0] > x0 && p[0] < x1 && p[1] > y0 && p[1] < y1 && p[2] < height(p[0], p[1])) {
          let [a, b] = [last, t]
          for (let k = 0; k < 12; k++) {
            const m = (a + b) / 2
            const q = [0, 1, 2].map((i) => cam!.eye[i] + d[i] * m)
            if (q[2] < height(q[0], q[1])) b = m
            else a = m
          }
          return [cam.eye[0] + d[0] * b, cam.eye[1] + d[1] * b]
        }
        last = t
      }
      return null
    },
    draw(c: Cam, look: Look, extra: { balls?: Ball[]; ring?: number; dpr?: number; dark?: number } = {}) {
      if (!to || !from || gl.isContextLost()) return
      const dpr = extra.dpr ?? Math.min(2, devicePixelRatio || 1)
      const [W, H] = [Math.max(1, Math.round(canvas.clientWidth * dpr)), Math.max(1, Math.round(canvas.clientHeight * dpr))]
      if (canvas.width !== W || canvas.height !== H) ((canvas.width = W), (canvas.height = H))
      const ct = Math.cos(c.tilt)
      const eye: V3 = [c.at[0] + c.dist * ct * Math.sin(c.yaw), c.at[1] - c.dist * ct * Math.cos(c.yaw), c.at[2] + c.dist * Math.sin(c.tilt)]
      const fwd = unit(sub(c.at, eye))
      const right = unit(cross(fwd, [0, 0, 1]))
      const up = cross(right, fwd)
      const [aspect, tan, near, far] = [W / H, Math.tan(c.fov / 2), 0.1, 80]
      const shift = c.shift ?? [0, 0]
      const [fx, fy, A, B] = [1 / (tan * aspect), 1 / tan, (far + near) / (near - far), (2 * far * near) / (near - far)]
      // view then projection, column-major; the shift slides the picture without turning the camera
      const row = (r: V3) => [r[0], r[1], r[2], -dot(r, eye)]
      const [R, U, F] = [row(right), row(up), row(fwd)]
      const VP = new Float32Array(16)
      for (let k = 0; k < 4; k++) {
        VP[k * 4] = R[k] * fx + F[k] * shift[0]
        VP[k * 4 + 1] = U[k] * fy + F[k] * shift[1]
        VP[k * 4 + 2] = -F[k] * A + (k === 3 ? B : 0)
        VP[k * 4 + 3] = F[k]
      }
      cam = { eye, VP, right, up, fwd, tan, aspect, shift }
      const L = unit(look.sun)
      const [lo, hi] = o.range ?? [from.lo + (to.lo - from.lo) * morph, from.hi + (to.hi - from.hi) * morph]
      const base = lo - 0.22 * (hi - lo) - 0.12
      gl.viewport(0, 0, W, H)
      const sky = hex(look.sky)
      gl.clearColor(...(o.block ? [0, 0, 0, 0] : [...sky, 1]) as [number, number, number, number])
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      gl.enable(gl.DEPTH_TEST)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, from.t)
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(gl.TEXTURE_2D, to.t)
      const d = field!.dom
      const use = (p: ReturnType<typeof program>) => {
        gl.useProgram(p.p)
        gl.uniform1i(p.at('A'), 0)
        gl.uniform1i(p.at('B'), 1)
        gl.uniform4f(p.at('dom'), d[0], d[1], d[2], d[3])
        gl.uniform2f(p.at('res'), to!.nx, to!.ny)
        gl.uniformMatrix4fv(p.at('VP'), false, VP)
        for (const [n, v] of Object.entries({ morph, step_: o.step * o.zs, zlo: lo, zhi: hi, lineAlpha: look.lineAlpha, power: look.power, fillPower: look.fillPower, fog0: o.fog?.[0] ?? 1e3, fog1: o.fog?.[1] ?? 2e3, floor_: base })) gl.uniform1f(p.at(n), v)
        for (const [n, v] of Object.entries({ eye, L, sky, light: lin(look.light), fill: lin(look.fill), line: lin(look.line) })) gl.uniform3f(p.at(n), v[0], v[1], v[2])
        gl.uniform3fv(p.at('ramp[0]'), look.ramp.flatMap(lin))
      }
      const balls = (extra.balls ?? []).map((b) => {
        const n = normal(b.p[0], b.p[1])
        return { ...b, c: [b.p[0] + n[0] * b.r, b.p[1] + n[1] * b.r, height(b.p[0], b.p[1]) + n[2] * b.r] }
      })
      if (floor && quad) {
        use(floor)
        gl.uniform2f(floor.at('lean'), (-L[0] / Math.max(0.3, L[2])) * 0.26, (-L[1] / Math.max(0.3, L[2])) * 0.26)
        gl.uniform1f(floor.at('dark'), extra.dark ?? 0.35)
        gl.enable(gl.BLEND)
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
        gl.depthMask(false)
        gl.bindVertexArray(quad.a)
        gl.drawArrays(gl.TRIANGLES, 0, 6)
        gl.depthMask(true)
        gl.disable(gl.BLEND)
      }
      use(land)
      gl.uniform1f(land.at('ring'), extra.ring === undefined ? -99 : extra.ring * o.zs)
      gl.uniform4fv(land.at('balls[0]'), [0, 1, 2].flatMap((i) => (balls[i] ? [...balls[i].c, balls[i].r] : [0, 0, 0, 0])))
      gl.bindVertexArray(gridVao.a)
      gl.drawElements(gl.TRIANGLES, gridVao.n, gl.UNSIGNED_INT, 0)
      if (side && sideVao) {
        use(side)
        gl.bindVertexArray(sideVao.a)
        gl.drawArrays(gl.TRIANGLES, 0, sideVao.n)
      }
      if (cords.length || balls.length) {
        use(solid)
        gl.uniform4f(solid.at('place'), 0, 0, 0, 1)
        gl.uniform1f(solid.at('gloss'), 0.25)
        for (const k of cords) {
          gl.uniform3f(solid.at('color'), ...k.color)
          gl.bindVertexArray(k.v.a)
          gl.drawElements(gl.TRIANGLES, k.upto * SIDES * 6, gl.UNSIGNED_INT, 0)
        }
        gl.uniform1f(solid.at('gloss'), 1)
        gl.bindVertexArray(ballVao.a)
        for (const b of balls) {
          gl.uniform4f(solid.at('place'), b.c[0], b.c[1], b.c[2], b.r)
          gl.uniform3f(solid.at('color'), ...lin(b.color))
          gl.drawElements(gl.TRIANGLES, ballVao.n, gl.UNSIGNED_INT, 0)
        }
      }
      gl.bindVertexArray(null)
    },
    dispose() {
      gl.getExtension('WEBGL_lose_context')?.loseContext()
    },
  }
}
export type Relief = NonNullable<ReturnType<typeof createRelief>>

/** Blend two looks, so changing theme moves the sun instead of cutting. */
export function between(a: Look, b: Look, t: number): Look {
  const c = (x: string, y: string) => '#' + hex(x).map((v, i) => Math.round((v + (hex(y)[i] - v) * t) * 255).toString(16).padStart(2, '0')).join('')
  const n = (x: number, y: number) => x + (y - x) * t
  return {
    ramp: a.ramp.map((r, i) => c(r, b.ramp[i])),
    sky: c(a.sky, b.sky),
    sun: a.sun.map((v, i) => n(v, b.sun[i])) as V3,
    light: c(a.light, b.light),
    power: n(a.power, b.power),
    fill: c(a.fill, b.fill),
    fillPower: n(a.fillPower, b.fillPower),
    line: c(a.line, b.line),
    lineAlpha: n(a.lineAlpha, b.lineAlpha),
  }
}

/** For the dark stages inside lessons, where the ramp comes from the figure's own colours. */
export const FIGURE: Omit<Look, 'ramp'> = { sky: '#0a0a0c', sun: [-0.62, -0.1, 0.62], light: '#fff3e4', power: 1.15, fill: '#9db4ee', fillPower: 0.42, line: '#06070b', lineAlpha: 0.5 }

/** Pale stone with green valleys: green is Lemma's colour for a result, and the lowest ground is the result a model is after. */
export const LOOKS: Record<'light' | 'dark', Look> = {
  light: { ramp: ['#04493c', '#1f8268', '#9ccdb0', '#f1ece0', '#faf6ee', '#ffffff'], sky: '#f5f5f7', sun: [-0.74, 0.36, 0.52], light: '#ffeccf', power: 1.45, fill: '#a9c4f5', fillPower: 0.6, line: '#12332d', lineAlpha: 0.5 },
  dark: { ramp: ['#032c26', '#0b5a49', '#4d7d72', '#9a9aa6', '#b9b7c0', '#dcd8dc'], sky: '#08090c', sun: [-0.88, 0.26, 0.23], light: '#ff9d6e', power: 0.8, fill: '#4a5ea6', fillPower: 0.2, line: '#04060a', lineAlpha: 0.62 },
}
