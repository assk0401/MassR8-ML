import * as d3 from "d3";
import "./style.css";

const width = 900;
const height = 520;
const margin = { top: 35, right: 40, bottom: 90, left: 110 };

const svg = d3
  .select("#app")
  .append("svg")
  .attr("viewBox", `0 0 ${width} ${height}`)
  .attr("role", "img")
  .attr("aria-label", "Evolución de la masa del satélite");

d3.csv("/satellite.csv", (row) => ({
  time: Number(row.snaptkinfsnap),
  mass: Number(row.fdminf),
  massLost25: Number(row["25%massLost"]),
})).then((data) => {
  const valid = data
    .filter((d) =>
      Number.isFinite(d.time) &&
      Number.isFinite(d.mass) &&
      Number.isFinite(d.massLost25)
    )
    .sort((a, b) => a.time - b.time);

  if (valid.length === 0) {
    throw new Error("No hay filas válidas en satellite.csv");
  }

  const targetX = valid[0].massLost25;
  const targetPoint = valid.reduce((closest, d) =>
    Math.abs(d.time - targetX) < Math.abs(closest.time - targetX)
      ? d
      : closest
  );

  const x = d3
    .scaleLinear()
    .domain([0, 8])
    .range([margin.left, width - margin.right]);

  const y = d3
    .scaleLinear()
    .domain([0, 1.25])
    .range([height - margin.bottom, margin.top]);

  // Eje X
  svg
    .append("g")
    .attr("class", "axis")
    .attr("transform", `translate(0,${y(0)})`)
    .call(d3.axisBottom(x));

  // Eje Y: muestra solo las etiquetas 0.75 y 1.0
  svg
    .append("g")
    .attr("class", "axis")
    .attr("transform", `translate(${x(0)},0)`)
    .call(
      d3
        .axisLeft(y)
        .tickValues([0.75, 1.0])
        .tickFormat((value) => (value === 1 ? "1.0" : "0.75"))
    );

  // Etiquetas de los ejes
  svg
    .append("text")
    .attr("class", "axis-label")
    .attr("x", (margin.left + width - margin.right) / 2)
    .attr("y", height - 25)
    .attr("text-anchor", "middle")
    .text("Time since infall [Gyr]");

  svg
    .append("text")
    .attr("class", "axis-label")
    .attr("transform", "rotate(-90)")
    .attr("x", -(margin.top + height - margin.bottom) / 2)
    .attr("y", 32)
    .attr("text-anchor", "middle")
    .text("% of mass since infall");

  // Curva evolutiva
  const line = d3
    .line()
    .x((d) => x(d.time))
    .y((d) => y(d.mass));

  const curve = svg
    .append("path")
    .datum(valid)
    .attr("class", "evolution-line")
    .attr("d", line);

  // Animación de dibujo de la curva
  const length = curve.node().getTotalLength();

  curve
    .attr("stroke-dasharray", `${length} ${length}`)
    .attr("stroke-dashoffset", length)
    .transition()
    .duration(2200)
    .ease(d3.easeLinear)
    .attr("stroke-dashoffset", 0);

  // Marcador inicial en (0, 1)
  svg
    .append("circle")
    .attr("cx", x(0))
    .attr("cy", y(1))
    .attr("r", 7)
    .attr("class", "start-marker");

  svg
    .append("text")
    .attr("x", x(0) + 12)
    .attr("y", y(1) - 12)
    .attr("class", "annotation")
    .text("Infall");

  // Marcador X en el final de la curva
  const end = valid[valid.length - 1];

  svg
    .append("path")
    .attr("d", d3.symbol().type(d3.symbolCross).size(130))
    .attr("transform", `translate(${x(end.time)},${y(end.mass)})`)
    .attr("class", "end-marker");

  // Triángulo en el punto cuyo tiempo está más cerca de 25% mass lost
  svg
    .append("path")
    .attr("d", d3.symbol().type(d3.symbolTriangle).size(150))
    .attr("transform", `translate(${x(targetPoint.time)},${y(targetPoint.mass)})`)
    .attr("class", "target-marker");

  // Tick vertical en el eje X en targetX y su etiqueta
  svg
    .append("line")
    .attr("x1", x(targetX))
    .attr("x2", x(targetX))
    .attr("y1", y(0))
    .attr("y2", y(0) + 10)
    .attr("class", "custom-tick");

  svg
    .append("text")
    .attr("x", x(targetX))
    .attr("y", y(0) + 32)
    .attr("text-anchor", "middle")
    .attr("class", "tick-label")
    .text("t₇₅%");
});
