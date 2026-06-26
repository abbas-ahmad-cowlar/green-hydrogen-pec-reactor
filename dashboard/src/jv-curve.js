/**
 * jv-curve.js — Interactive J-V Curve Chart (D3.js)
 *
 * Plots J_photoanode and J_cathode vs voltage.
 * Shows operating point at intersection.
 * Draggable voltage marker linked to the voltage slider.
 */

import * as d3 from 'd3';

export class JVCurve {
  constructor(containerId, data, onVoltageChange) {
    this.containerId = containerId;
    this.data = data;
    this.onVoltageChange = onVoltageChange;
    this.currentVoltage = 1.80;
    this.svg = null;
    this.margin = { top: 16, right: 100, bottom: 36, left: 56 };

    this._init();
    window.addEventListener('resize', () => this._resize());
  }

  _init() {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    // Clear any existing
    container.innerHTML = '';

    const rect = container.getBoundingClientRect();
    const width = rect.width;
    const height = rect.height;
    const iw = width - this.margin.left - this.margin.right;
    const ih = height - this.margin.top - this.margin.bottom;

    this.svg = d3.select(`#${this.containerId}`)
      .append('svg')
      .attr('width', width)
      .attr('height', height);

    const g = this.svg.append('g')
      .attr('transform', `translate(${this.margin.left},${this.margin.top})`);

    this.g = g;
    this.iw = iw;
    this.ih = ih;

    // Scales
    const voltages = this.data.voltages;
    const jop = this.data.J_op;
    const maxJ = Math.max(...jop) * 1.2 || 10;

    this.xScale = d3.scaleLinear()
      .domain([voltages[0], voltages[voltages.length - 1]])
      .range([0, iw]);

    this.yScale = d3.scaleLinear()
      .domain([0, maxJ])
      .range([ih, 0]);

    // Grid
    g.append('g')
      .attr('class', 'grid')
      .attr('transform', `translate(0,${ih})`)
      .call(d3.axisBottom(this.xScale).ticks(8).tickSize(-ih).tickFormat(''))
      .selectAll('.domain').remove();

    g.append('g')
      .attr('class', 'grid')
      .call(d3.axisLeft(this.yScale).ticks(5).tickSize(-iw).tickFormat(''))
      .selectAll('.domain').remove();

    // Axes
    g.append('g')
      .attr('class', 'axis')
      .attr('transform', `translate(0,${ih})`)
      .call(d3.axisBottom(this.xScale).ticks(8));

    g.append('g')
      .attr('class', 'axis')
      .call(d3.axisLeft(this.yScale).ticks(5));

    // Axis labels
    g.append('text')
      .attr('x', iw / 2)
      .attr('y', ih + 30)
      .attr('text-anchor', 'middle')
      .attr('fill', '#8888aa')
      .attr('font-size', '11px')
      .text('Applied Voltage (V vs RHE)');

    g.append('text')
      .attr('x', -ih / 2)
      .attr('y', -40)
      .attr('text-anchor', 'middle')
      .attr('transform', 'rotate(-90)')
      .attr('fill', '#8888aa')
      .attr('font-size', '11px')
      .text('Current Density (mA/cm²)');

    // J_op curve (operating current)
    const line = d3.line()
      .x((d, i) => this.xScale(voltages[i]))
      .y((d) => this.yScale(d))
      .curve(d3.curveMonotoneX);

    // Glow filter
    const defs = this.svg.append('defs');
    const filter = defs.append('filter').attr('id', 'glow');
    filter.append('feGaussianBlur').attr('stdDeviation', '2').attr('result', 'blur');
    filter.append('feMerge')
      .selectAll('feMergeNode')
      .data(['blur', 'SourceGraphic'])
      .enter()
      .append('feMergeNode')
      .attr('in', d => d);

    // Main curve
    g.append('path')
      .datum(jop)
      .attr('fill', 'none')
      .attr('stroke', '#00d4ff')
      .attr('stroke-width', 2.5)
      .attr('filter', 'url(#glow)')
      .attr('d', line);

    // Area under curve
    const area = d3.area()
      .x((d, i) => this.xScale(voltages[i]))
      .y0(ih)
      .y1((d) => this.yScale(d))
      .curve(d3.curveMonotoneX);

    g.append('path')
      .datum(jop)
      .attr('fill', 'url(#areaGradient)')
      .attr('opacity', 0.15)
      .attr('d', area);

    // Area gradient
    const areaGrad = defs.append('linearGradient')
      .attr('id', 'areaGradient')
      .attr('x1', '0%').attr('y1', '0%')
      .attr('x2', '0%').attr('y2', '100%');
    areaGrad.append('stop').attr('offset', '0%').attr('stop-color', '#00d4ff');
    areaGrad.append('stop').attr('offset', '100%').attr('stop-color', 'transparent');

    // η_F curve (secondary, dashed)
    if (this.data.eta_F) {
      const etaScale = d3.scaleLinear()
        .domain([0, 100])
        .range([ih, 0]);

      const etaLine = d3.line()
        .x((d, i) => this.xScale(voltages[i]))
        .y((d) => etaScale(d))
        .curve(d3.curveMonotoneX);

      g.append('path')
        .datum(this.data.eta_F)
        .attr('fill', 'none')
        .attr('stroke', '#00ff88')
        .attr('stroke-width', 1.5)
        .attr('stroke-dasharray', '6,3')
        .attr('opacity', 0.6)
        .attr('d', etaLine);

      // Right axis for η_F
      const rightAxis = d3.axisRight(etaScale).ticks(5);
      g.append('g')
        .attr('class', 'axis')
        .attr('transform', `translate(${iw},0)`)
        .call(rightAxis);

      g.append('text')
        .attr('x', iw + 45)
        .attr('y', ih / 2)
        .attr('text-anchor', 'middle')
        .attr('transform', `rotate(90, ${iw + 45}, ${ih / 2})`)
        .attr('fill', '#00ff88')
        .attr('font-size', '10px')
        .text('η_F (%)');
    }

    // Operating point marker
    this.marker = g.append('g').attr('class', 'op-marker');

    // Vertical line
    this.markerLine = this.marker.append('line')
      .attr('y1', 0)
      .attr('y2', ih)
      .attr('stroke', '#ffaa00')
      .attr('stroke-width', 1)
      .attr('stroke-dasharray', '4,2')
      .attr('opacity', 0.6);

    // Dot on curve
    this.markerDot = this.marker.append('circle')
      .attr('r', 6)
      .attr('fill', '#ffaa00')
      .attr('stroke', '#0a0a1a')
      .attr('stroke-width', 2)
      .attr('filter', 'url(#glow)');

    // Label
    this.markerLabel = this.marker.append('text')
      .attr('fill', '#ffaa00')
      .attr('font-size', '11px')
      .attr('font-family', "'JetBrains Mono', monospace")
      .attr('font-weight', '500');

    // Legend
    const legend = g.append('g')
      .attr('transform', `translate(${iw - 120}, 8)`);

    legend.append('line')
      .attr('x1', 0).attr('y1', 0).attr('x2', 20).attr('y2', 0)
      .attr('stroke', '#00d4ff').attr('stroke-width', 2);
    legend.append('text')
      .attr('x', 25).attr('y', 4)
      .attr('fill', '#8888aa').attr('font-size', '10px')
      .text('J_op');

    legend.append('line')
      .attr('x1', 0).attr('y1', 16).attr('x2', 20).attr('y2', 16)
      .attr('stroke', '#00ff88').attr('stroke-width', 1.5)
      .attr('stroke-dasharray', '6,3');
    legend.append('text')
      .attr('x', 25).attr('y', 20)
      .attr('fill', '#8888aa').attr('font-size', '10px')
      .text('η_F');

    // Drag interaction on voltage
    const self = this;
    const drag = d3.drag()
      .on('drag', function(event) {
        const mouseX = event.x;
        const v = self.xScale.invert(mouseX);
        const clamped = Math.max(voltages[0], Math.min(voltages[voltages.length - 1], v));
        self.setVoltage(clamped);
        if (self.onVoltageChange) self.onVoltageChange(clamped);
      });

    // Invisible drag area
    g.append('rect')
      .attr('width', iw)
      .attr('height', ih)
      .attr('fill', 'transparent')
      .attr('cursor', 'crosshair')
      .call(drag);

    this.setVoltage(this.currentVoltage);
  }

  setVoltage(v) {
    this.currentVoltage = v;
    if (!this.xScale || !this.yScale || !this.data) return;

    const voltages = this.data.voltages;
    const jop = this.data.J_op;

    // Find nearest
    let idx = 0, minDist = Infinity;
    for (let i = 0; i < voltages.length; i++) {
      const d = Math.abs(voltages[i] - v);
      if (d < minDist) { minDist = d; idx = i; }
    }

    const x = this.xScale(voltages[idx]);
    const y = this.yScale(jop[idx]);

    this.markerLine
      .transition().duration(100)
      .attr('x1', x).attr('x2', x);

    this.markerDot
      .transition().duration(100)
      .attr('cx', x).attr('cy', y);

    this.markerLabel
      .transition().duration(100)
      .attr('x', x + 8)
      .attr('y', y - 10)
      .text(`${voltages[idx].toFixed(2)}V, ${jop[idx].toFixed(2)} mA/cm²`);
  }

  _resize() {
    this._init();
  }
}
