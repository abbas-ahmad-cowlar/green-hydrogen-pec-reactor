// Particle vertex shader — Poiseuille velocity field on GPU
// Each particle carries its position in an attribute buffer.
// The shader updates visual properties (size, color) based on local velocity.

uniform float u_maxVelocity;    // Max velocity (mm/s)
uniform float u_particleScale;  // Base particle size
uniform float u_channelHeight;  // H in world units (after scaling)
uniform float u_channelWidth;   // W in world units (after scaling)

attribute float a_speed;        // Pre-computed speed for this particle

varying float v_speed;          // Pass speed to fragment shader for coloring
varying float v_alpha;          // Transparency based on speed

void main() {
  v_speed = a_speed;
  v_alpha = 0.4 + 0.6 * (a_speed / max(u_maxVelocity, 0.001));

  // Size varies with speed: faster particles are larger
  float sizeFactor = 0.5 + 1.5 * (a_speed / max(u_maxVelocity, 0.001));
  gl_PointSize = u_particleScale * sizeFactor;

  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
