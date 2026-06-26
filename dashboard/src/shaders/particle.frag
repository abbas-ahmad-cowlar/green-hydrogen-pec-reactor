// Particle fragment shader — viridis-inspired coloring by speed

varying float v_speed;
varying float v_alpha;

// Simplified viridis colormap (5-point LUT)
vec3 viridis(float t) {
  t = clamp(t, 0.0, 1.0);
  // Dark purple → blue → teal → green → yellow
  vec3 c0 = vec3(0.267, 0.004, 0.329);  // 0.0
  vec3 c1 = vec3(0.282, 0.141, 0.458);  // 0.25
  vec3 c2 = vec3(0.129, 0.400, 0.537);  // 0.5
  vec3 c3 = vec3(0.153, 0.639, 0.392);  // 0.75
  vec3 c4 = vec3(0.993, 0.906, 0.144);  // 1.0

  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

void main() {
  // Circular point shape
  vec2 center = gl_PointCoord - vec2(0.5);
  float dist = length(center);
  if (dist > 0.5) discard;

  // Soft edge
  float alpha = v_alpha * smoothstep(0.5, 0.3, dist);

  // Color by speed
  vec3 color = viridis(v_speed);

  // Add slight glow for fast particles
  float glow = v_speed * 0.3 * smoothstep(0.4, 0.1, dist);
  color += glow;

  gl_FragColor = vec4(color, alpha);
}
