const CLUSTER_COLORS = [
  "#059669",
  "#0d9488",
  "#0284c7",
  "#2563eb",
  "#4f46e5",
  "#7c3aed",
  "#d97706",
  "#ea580c",
  "#dc2626",
  "#be123c"
];

const PRESETS = {
  eco: { car: "Fiat", model: "500 Eco", volume: 950, weight: 900, co2: 91 },
  mid: { car: "Skoda", model: "Octavia", volume: 1600, weight: 1400, co2: 99 },
  high: { car: "Mercedes", model: "SLK", volume: 2400, weight: 1550, co2: 118 }
};

let overviewData = null;
let pcaChart = null;
let clusterBarChart = null;
let evalChart = null;
let predictedPoint = null;

function colorForCluster(clusterId) {
  return CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length];
}

async function initDashboard() {
  const res = await fetch("/api/overview");
  overviewData = await res.json();

  document.getElementById("stat-k").textContent = overviewData.best_k;
  document.getElementById("stat-cars").textContent = overviewData.cars.length;
  const totalVar = (
    (overviewData.pca_variance_ratio[0] + overviewData.pca_variance_ratio[1]) *
    100
  ).toFixed(1);
  document.getElementById("stat-pca").textContent = `${totalVar}%`;
  document.getElementById(
    "pca-subtitle"
  ).textContent = `PC1 (${(overviewData.pca_variance_ratio[0] * 100).toFixed(
    1
  )}%) + PC2 (${(overviewData.pca_variance_ratio[1] * 100).toFixed(1)}%)`;

  populateClusterFilter(overviewData.cluster_summary);
  renderSummaryTable(overviewData.cluster_summary);
  renderCarsTable();
  renderPcaChart();
  renderClusterBarChart(overviewData.cluster_summary);
  renderEvalChart(overviewData.evaluation);
}

function populateClusterFilter(summary) {
  const select = document.getElementById("filter-cluster");
  summary.forEach((row) => {
    const opt = document.createElement("option");
    opt.value = String(row.Cluster);
    opt.textContent = `Cluster ${row.Cluster} — ${row.Segment}`;
    select.appendChild(opt);
  });
}

function renderSummaryTable(summary) {
  const tbody = document.querySelector("#summary-table tbody");
  tbody.innerHTML = "";
  summary.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>#${row.Cluster}</strong></td>
      <td><span class="segment-pill" style="background:${colorForCluster(
        row.Cluster
      )}">${row.Segment}</span></td>
      <td>${row.Cars}</td>
      <td>${row.Car_Share_Pct}%</td>
      <td>${row.Avg_Volume} cc</td>
      <td>${row.Avg_Weight} kg</td>
      <td><strong>${row.Avg_CO2} g/km</strong></td>
      <td>${row.Min_CO2} – ${row.Max_CO2}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderCarsTable() {
  if (!overviewData) return;
  const query = document.getElementById("search-cars").value.trim().toLowerCase();
  const clusterFilter = document.getElementById("filter-cluster").value;

  const filtered = overviewData.cars.filter((c) => {
    const matchesQuery =
      !query ||
      c.Car.toLowerCase().includes(query) ||
      c.Model.toLowerCase().includes(query);
    const matchesCluster =
      clusterFilter === "all" || String(c.Cluster) === clusterFilter;
    return matchesQuery && matchesCluster;
  });

  const tbody = document.querySelector("#cars-table tbody");
  tbody.innerHTML = "";
  filtered.forEach((c) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${c.Car}</strong></td>
      <td>${c.Model}</td>
      <td>${c.Volume}</td>
      <td>${c.Weight}</td>
      <td>${c.CO2}</td>
      <td>#${c.Cluster}</td>
      <td><span class="segment-pill" style="background:${colorForCluster(
        c.Cluster
      )}">${c.Segment}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderPcaChart() {
  const ctx = document.getElementById("pca-chart");
  const grouped = new Map();
  overviewData.cars.forEach((car) => {
    if (!grouped.has(car.Cluster)) grouped.set(car.Cluster, []);
    grouped.get(car.Cluster).push({
      x: car.PC1,
      y: car.PC2,
      carLabel: `${car.Car} ${car.Model} (Vol: ${car.Volume}, Wt: ${car.Weight}, CO2: ${car.CO2})`
    });
  });

  const datasets = Array.from(grouped.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([clusterId, points]) => ({
      label: `C${clusterId}`,
      data: points,
      backgroundColor: colorForCluster(clusterId),
      pointRadius: 6,
      pointHoverRadius: 8
    }));

  if (predictedPoint) {
    datasets.push({
      label: "Your Car",
      data: [predictedPoint],
      backgroundColor: "#facc15",
      borderColor: "#0f172a",
      borderWidth: 2,
      pointStyle: "star",
      pointRadius: 12,
      pointHoverRadius: 14
    });
  }

  if (pcaChart) pcaChart.destroy();
  pcaChart = new Chart(ctx, {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label: (item) => item.raw.carLabel || `(${item.raw.x}, ${item.raw.y})`
          }
        }
      },
      scales: {
        x: { title: { display: true, text: "Principal Component 1" } },
        y: { title: { display: true, text: "Principal Component 2" } }
      }
    }
  });
}

function renderClusterBarChart(summary) {
  const ctx = document.getElementById("cluster-bar-chart");
  if (clusterBarChart) clusterBarChart.destroy();
  clusterBarChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: summary.map((r) => `C${r.Cluster}`),
      datasets: [
        {
          label: "Avg CO₂ (g/km)",
          data: summary.map((r) => r.Avg_CO2),
          backgroundColor: summary.map((r) => colorForCluster(r.Cluster)),
          yAxisID: "y"
        },
        {
          label: "Car Count",
          data: summary.map((r) => r.Cars),
          type: "line",
          borderColor: "#0f172a",
          backgroundColor: "#0f172a",
          tension: 0.25,
          yAxisID: "y1"
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" } },
      scales: {
        y: {
          beginAtZero: false,
          title: { display: true, text: "Avg CO₂ (g/km)" }
        },
        y1: {
          position: "right",
          beginAtZero: true,
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Cars" }
        }
      }
    }
  });
}

function renderEvalChart(evaluation) {
  const ctx = document.getElementById("eval-chart");
  if (evalChart) evalChart.destroy();
  evalChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: evaluation.map((e) => `K=${e.k}`),
      datasets: [
        {
          label: "Silhouette Score",
          data: evaluation.map((e) => e.silhouette),
          borderColor: "#1d4ed8",
          backgroundColor: "#1d4ed8",
          tension: 0.2,
          yAxisID: "y"
        },
        {
          label: "Inertia",
          data: evaluation.map((e) => e.inertia),
          borderColor: "#d97706",
          backgroundColor: "#d97706",
          borderDash: [5, 4],
          tension: 0.2,
          yAxisID: "y1"
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" } },
      scales: {
        y: { title: { display: true, text: "Silhouette Score" } },
        y1: {
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Inertia" }
        }
      }
    }
  });
}

async function handlePredict(e) {
  e.preventDefault();
  const errEl = document.getElementById("form-error");
  errEl.textContent = "";

  const payload = {
    car: document.getElementById("car").value,
    model: document.getElementById("model").value,
    volume: document.getElementById("volume").value,
    weight: document.getElementById("weight").value,
    co2: document.getElementById("co2").value
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) {
      errEl.textContent = data.error || "Prediction failed.";
      return;
    }

    document.getElementById("prediction-result").classList.remove("hidden");
    document.getElementById("res-segment").textContent = data.segment;
    const badge = document.getElementById("res-cluster-badge");
    badge.textContent = `Cluster #${data.cluster}`;
    badge.style.background = colorForCluster(data.cluster);

    document.getElementById("res-rec").textContent = data.recommendation;
    document.getElementById("res-cent-vol").textContent = `${data.centroid.volume} cc`;
    document.getElementById("res-cent-wt").textContent = `${data.centroid.weight} kg`;
    document.getElementById("res-cent-co2").textContent = `${data.centroid.co2} g/km`;
    document.getElementById(
      "res-pca"
    ).textContent = `(${data.pca_coords.pc1}, ${data.pca_coords.pc2})`;

    const list = document.getElementById("nearest-list");
    list.innerHTML = "";
    data.nearest_cars.forEach((c) => {
      const li = document.createElement("li");
      li.innerHTML = `
        <span><strong>${c.Car} ${c.Model}</strong> · Vol ${c.Volume}, Wt ${c.Weight}, CO₂ ${c.CO2}</span>
        <span>Cluster #${c.Cluster} (dist ${c.distance})</span>
      `;
      list.appendChild(li);
    });

    predictedPoint = {
      x: data.pca_coords.pc1,
      y: data.pca_coords.pc2,
      carLabel: `Predicted: ${data.input.car} ${data.input.model} → Cluster #${data.cluster}`
    };
    renderPcaChart();
  } catch (err) {
    errEl.textContent = "Network error while contacting prediction API.";
  }
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.dataset.preset];
    document.getElementById("car").value = p.car;
    document.getElementById("model").value = p.model;
    document.getElementById("volume").value = p.volume;
    document.getElementById("weight").value = p.weight;
    document.getElementById("co2").value = p.co2;
  });
});

document.getElementById("predict-form").addEventListener("submit", handlePredict);
document.getElementById("search-cars").addEventListener("input", renderCarsTable);
document.getElementById("filter-cluster").addEventListener("change", renderCarsTable);

initDashboard();
