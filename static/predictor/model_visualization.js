(function () {
  'use strict';

  const lab = document.getElementById('modelLab');
  if (!lab) return;

  const brands = JSON.parse(document.getElementById('hang-xe-data').textContent);
  const years = JSON.parse(document.getElementById('nam-sx-data').textContent);
  const specs = JSON.parse(document.getElementById('car-specs-data').textContent);
  const endpoint = lab.dataset.endpoint;
  const currentYear = Number(lab.dataset.currentYear);
  const animationDuration = 14000;
  const elements = {
    brand: document.getElementById('labBrand'),
    model: document.getElementById('labModel'),
    year: document.getElementById('labYear'),
    yearValue: document.getElementById('labYearValue'),
    mileage: document.getElementById('labMileage'),
    mileageValue: document.getElementById('labMileageValue'),
    fuel: document.getElementById('labFuel'),
    transmission: document.getElementById('labTransmission'),
    condition: document.getElementById('labCondition'),
    owners: document.getElementById('labOwners'),
    origin: document.getElementById('labOrigin'),
    color: document.getElementById('labColor'),
    run: document.getElementById('runModelButton'),
    loading: document.getElementById('visualizationLoading'),
    vehicle: document.getElementById('workspaceVehicle'),
    price: document.getElementById('predictionPrice'),
    ratio: document.getElementById('predictionRatio'),
    confidence: document.getElementById('predictionConfidence'),
    status: document.getElementById('flowStatus'),
    statusDot: document.getElementById('statusDot'),
    stageCaption: document.getElementById('currentStageCaption'),
    restartAnimation: document.getElementById('restartAnimation'),
    toggleAnimation: document.getElementById('toggleAnimation'),
    animationSpeed: document.getElementById('animationSpeed'),
    timeline: document.getElementById('timelineStrip'),
    cnnCanvas: document.getElementById('cnnCanvas'),
    lstmCanvas: document.getElementById('lstmCanvas')
  };

  let currentData = null;
  let renderedStage = -1;
  const playback = {
    running: true,
    speed: 1,
    offset: 0,
    startedAt: performance.now()
  };

  function setOptions(select, values) {
    select.innerHTML = '';
    values.forEach((value) => {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = value;
      select.appendChild(option);
    });
  }

  function updateVehicleOptions() {
    const brand = elements.brand.value;
    setOptions(elements.model, brands[brand] || []);
    updateModelOptions();
  }

  function updateModelOptions() {
    const brand = elements.brand.value;
    const model = elements.model.value;
    const minimumYear = Number(years[brand]?.[model] || 1990);
    const demonstrationYear = Math.max(minimumYear, currentYear - 6);
    elements.year.min = minimumYear;
    elements.year.max = currentYear;
    elements.year.value = demonstrationYear;
    elements.yearValue.textContent = demonstrationYear;

    const vehicleSpecs = specs[brand]?.[model] || {};
    setOptions(elements.fuel, vehicleSpecs.nhien_lieu || []);
    setOptions(elements.transmission, vehicleSpecs.hop_so || []);
  }

  function collectParams() {
    return new URLSearchParams({
      hang_xe: elements.brand.value,
      ten_xe: elements.model.value,
      nam_san_xuat: elements.year.value,
      km_da_di: elements.mileage.value,
      nhien_lieu: elements.fuel.value,
      hop_so: elements.transmission.value,
      tinh_trang: elements.condition.value,
      so_chu_so_huu: elements.owners.value,
      xuat_xu: elements.origin.value,
      mau_xe: elements.color.value
    });
  }

  function playbackState(now = performance.now()) {
    let elapsed = playback.offset;
    if (playback.running) {
      elapsed += (now - playback.startedAt) * playback.speed;
    }
    const cyclePosition = ((elapsed % animationDuration) + animationDuration) % animationDuration;
    return {
      stage: Math.min(5, Math.floor((cyclePosition / animationDuration) * 6))
    };
  }

  function storePlaybackOffset() {
    if (!playback.running) return;
    playback.offset = (
      playback.offset +
      (performance.now() - playback.startedAt) * playback.speed
    ) % animationDuration;
    playback.startedAt = performance.now();
  }

  function updatePlaybackButton() {
    const icon = elements.toggleAnimation.querySelector('i');
    icon.className = playback.running ? 'fa-solid fa-pause' : 'fa-solid fa-play';
    elements.toggleAnimation.title = playback.running ? 'Tạm dừng animation' : 'Tiếp tục animation';
  }

  function restartPlayback() {
    playback.offset = 0;
    playback.startedAt = performance.now();
    playback.running = true;
    renderedStage = -1;
    if (currentData) elements.status.textContent = 'Đang mô phỏng';
    updatePlaybackButton();
    updateStageUi(0);
  }

  function selectStage(stage) {
    playback.offset = (stage / 6) * animationDuration;
    playback.startedAt = performance.now();
    playback.running = false;
    renderedStage = -1;
    elements.status.textContent = 'Tạm dừng tại mốc';
    updatePlaybackButton();
    updateStageUi(stage);
  }

  async function runVisualization() {
    elements.run.disabled = true;
    elements.loading.classList.add('show');
    elements.status.textContent = 'Đang suy luận';
    elements.statusDot.classList.add('running');
    try {
      const response = await fetch(`${endpoint}?${collectParams().toString()}`, {
        headers: { 'X-Requested-With': 'XMLHttpRequest' }
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || 'Không thể đọc activation');
      currentData = payload;
      renderSummary(payload);
      restartPlayback();
    } catch (error) {
      elements.status.textContent = 'Có lỗi';
      showToast(error.message, 'error');
    } finally {
      elements.run.disabled = false;
      elements.loading.classList.remove('show');
      elements.statusDot.classList.remove('running');
    }
  }

  function renderSummary(data) {
    const vehicle = data.vehicle;
    const prediction = data.prediction;
    elements.vehicle.textContent = `${vehicle.brand} ${vehicle.model} · ${vehicle.year}`;
    elements.price.textContent = `${fmtNum(prediction.price)} triệu VNĐ`;
    elements.ratio.textContent = `${prediction.depreciation_ratio}%`;
    elements.confidence.textContent = `${prediction.confidence}%`;
    elements.timeline.innerHTML = data.timeline.map((stage, index) => `
      <button type="button" class="timeline-step" data-stage="${index}" title="Dừng tại bước ${index + 1}">
        <strong>${stage.progress}% vòng đời</strong>
        <span>${fmtNum(stage.mileage)} km · ${stage.age} năm</span>
      </button>
    `).join('');
    elements.timeline.querySelectorAll('.timeline-step').forEach((step) => {
      step.addEventListener('click', () => selectStage(Number(step.dataset.stage)));
    });
  }

  function matrixExtent(matrix) {
    let extent = 0.00001;
    matrix.forEach((row) => row.forEach((value) => {
      extent = Math.max(extent, Math.abs(value));
    }));
    return extent;
  }

  function updateStageUi(stage) {
    if (!currentData || renderedStage === stage) return;
    renderedStage = stage;
    elements.stageCaption.textContent = `Bước ${stage + 1}/6`;
    elements.timeline.querySelectorAll('.timeline-step').forEach((step, index) => {
      step.classList.toggle('active', index === stage);
    });
    drawAll2D();
  }

  function activationColor(value, extent, branch, alpha) {
    const strength = Math.min(Math.abs(value) / extent, 1);
    if (branch === 'cnn') {
      return `rgba(6, 182, 212, ${0.08 + strength * 0.92 * alpha})`;
    }
    if (value >= 0) {
      return `rgba(249, 115, 22, ${0.08 + strength * 0.92 * alpha})`;
    }
    return `rgba(14, 116, 144, ${0.08 + strength * 0.92 * alpha})`;
  }

  function drawHeatmap(canvas, matrix, labels, branch, activeStage) {
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(bounds.width * dpr);
    canvas.height = Math.round(bounds.height * dpr);
    const context = canvas.getContext('2d');
    context.scale(dpr, dpr);
    context.clearRect(0, 0, bounds.width, bounds.height);

    const left = 54;
    const top = 18;
    const right = 20;
    const bottom = 34;
    const rows = matrix.length;
    const columns = matrix[0].length;
    const cellWidth = (bounds.width - left - right) / columns;
    const cellHeight = (bounds.height - top - bottom) / rows;
    const extent = matrixExtent(matrix);

    context.font = '10px Inter, sans-serif';
    context.textAlign = 'right';
    context.textBaseline = 'middle';
    matrix.forEach((row, rowIndex) => {
      context.fillStyle = '#64748b';
      context.fillText(`${rowIndex * 20}%`, left - 10, top + rowIndex * cellHeight + cellHeight / 2);
      row.forEach((value, columnIndex) => {
        const alpha = rowIndex === activeStage ? 1 : (rowIndex < activeStage ? 0.55 : 0.12);
        context.fillStyle = activationColor(value, extent, branch, alpha);
        context.fillRect(
          left + columnIndex * cellWidth + 1,
          top + rowIndex * cellHeight + 1,
          Math.max(cellWidth - 2, 1),
          Math.max(cellHeight - 2, 1)
        );
      });
      if (rowIndex === activeStage) {
        context.strokeStyle = branch === 'cnn' ? '#0e7490' : '#c2410c';
        context.lineWidth = 2;
        context.strokeRect(
          left,
          top + rowIndex * cellHeight,
          bounds.width - left - right,
          cellHeight
        );
      }
    });

    context.textAlign = 'center';
    context.textBaseline = 'top';
    labels.forEach((label, index) => {
      if (index % 2 !== 0) return;
      context.fillStyle = '#64748b';
      context.fillText(
        branch === 'cnn' ? `F${label}` : `U${label}`,
        left + index * cellWidth + cellWidth / 2,
        bounds.height - bottom + 10
      );
    });

    const strengths = matrix.map(
      (row) => row.reduce((sum, value) => sum + Math.abs(value), 0) / row.length
    );
    const maxStrength = Math.max(...strengths, 0.00001);
    context.beginPath();
    strengths.forEach((strength, index) => {
      const x = left + (index / (strengths.length - 1)) * (bounds.width - left - right);
      const y = top + (1 - strength / maxStrength) * 25;
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.strokeStyle = branch === 'cnn' ? '#0e7490' : '#c2410c';
    context.lineWidth = 2;
    context.stroke();
  }

  function drawAll2D() {
    if (!currentData) return;
    const activeStage = playbackState().stage;
    drawHeatmap(
      elements.cnnCanvas,
      currentData.cnn.matrix,
      currentData.cnn.filters,
      'cnn',
      activeStage
    );
    drawHeatmap(
      elements.lstmCanvas,
      currentData.lstm.matrix,
      currentData.lstm.units,
      'lstm',
      activeStage
    );
  }

  elements.brand.addEventListener('change', updateVehicleOptions);
  elements.model.addEventListener('change', updateModelOptions);
  elements.year.addEventListener('input', () => {
    elements.yearValue.textContent = elements.year.value;
  });
  elements.mileage.addEventListener('input', () => {
    elements.mileageValue.textContent = `${fmtNum(elements.mileage.value)} km`;
  });
  elements.run.addEventListener('click', runVisualization);
  elements.restartAnimation.addEventListener('click', restartPlayback);
  elements.toggleAnimation.addEventListener('click', () => {
    if (playback.running) {
      storePlaybackOffset();
      playback.running = false;
      elements.status.textContent = 'Đã tạm dừng';
    } else {
      playback.startedAt = performance.now();
      playback.running = true;
      elements.status.textContent = 'Đang mô phỏng';
    }
    updatePlaybackButton();
  });
  elements.animationSpeed.addEventListener('change', () => {
    storePlaybackOffset();
    playback.speed = Number(elements.animationSpeed.value);
    playback.startedAt = performance.now();
  });
  window.addEventListener('resize', drawAll2D);

  function animationLoop() {
    updateStageUi(playbackState().stage);
    requestAnimationFrame(animationLoop);
  }

  updateVehicleOptions();
  updatePlaybackButton();
  requestAnimationFrame(animationLoop);
  runVisualization();
})();
