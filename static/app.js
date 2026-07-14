/* =========================================================================
   Detección de Defectos en Superficie de Acero — lógica de la interfaz
   ========================================================================= */

(() => {
  "use strict";

  // ---- Estado ----
  let modeloSeleccionado = null;
  let archivoActual = null;
  let clasificando = false;
  let modelosInfo = {}; // nombre -> {accuracy, parametros, ...} (de /api/models)
  let historial = []; // últimas predicciones de la sesión (en memoria, no persiste)

  // ---- Referencias DOM ----
  const $ = (id) => document.getElementById(id);
  const dropzone = $("dropzone");
  const fileInput = $("file-input");
  const dzEmpty = $("dropzone-empty");
  const dzPreview = $("dropzone-preview");
  const previewImg = $("preview-img");
  const previewName = $("preview-name");
  const btnClear = $("btn-clear");
  const btnSelectFile = $("btn-select-file");
  const btnCamera = $("btn-camera");
  const cameraInput = $("camera-input");
  const chipsContainer = $("model-chips");
  const btnClassify = $("btn-classify");
  const btnLabel = btnClassify.querySelector(".btn-label");
  const btnSpinner = btnClassify.querySelector(".btn-spinner");
  const resultsEmpty = $("results-empty");
  const resultsLoading = $("results-loading");
  const resultsContent = $("results-content");
  const toast = $("toast");

  // ---- Toast de errores ----
  let toastTimer = null;
  function mostrarError(msg) {
    toast.textContent = msg;
    toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.add("hidden"), 5000);
  }

  // ---- Carga de modelos disponibles ----
  async function cargarModelos() {
    try {
      const res = await fetch("/api/models");
      if (!res.ok) throw new Error();
      const data = await res.json();
      renderChips(data.modelos || []);
    } catch {
      mostrarError("No se pudo obtener la lista de modelos. Verifica que el servidor esté activo.");
    }
  }

  function renderChips(modelos) {
    modelosInfo = {};
    modelos.forEach((m) => { modelosInfo[m.nombre] = m; });

    chipsContainer.innerHTML = "";
    if (!modelos.length) {
      chipsContainer.innerHTML =
        '<p style="color:var(--text-2);font-size:0.9rem;">Ningún modelo disponible en el servidor.</p>';
      return;
    }
    modelos.forEach((m) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.dataset.modelo = m.nombre;
      chip.setAttribute("role", "radio");
      chip.innerHTML = `
        ${m.recomendado ? '<span class="chip-reco">Recomendado</span>' : ""}
        <span class="chip-name">${m.nombre}</span>
        <span class="chip-acc">Accuracy ${(m.accuracy * 100).toFixed(2)}% · ${m.parametros}</span>`;
      chip.addEventListener("click", () => seleccionarModelo(m.nombre));
      chipsContainer.appendChild(chip);
    });
    const porDefecto = modelos.find((m) => m.recomendado) || modelos[0];
    seleccionarModelo(porDefecto.nombre);
  }

  function seleccionarModelo(nombre) {
    modeloSeleccionado = nombre;
    chipsContainer.querySelectorAll(".chip").forEach((c) => {
      const sel = c.dataset.modelo === nombre;
      c.classList.toggle("selected", sel);
      c.setAttribute("aria-checked", sel ? "true" : "false");
    });
    actualizarBoton();
  }

  // ---- Manejo de imagen ----
  function establecerArchivo(file, nombreVisible) {
    if (!file.type.startsWith("image/") && !/\.bmp$/i.test(file.name || "")) {
      mostrarError("El archivo seleccionado no es una imagen. Usa JPG, PNG o BMP.");
      return;
    }
    archivoActual = file;
    const url = URL.createObjectURL(file);
    previewImg.onload = () => URL.revokeObjectURL(url);
    previewImg.src = url;
    previewName.textContent = nombreVisible || file.name || "imagen";
    dzEmpty.classList.add("hidden");
    dzPreview.classList.remove("hidden");
    actualizarBoton();
  }

  function limpiarArchivo() {
    archivoActual = null;
    fileInput.value = "";
    previewImg.src = "";
    dzPreview.classList.add("hidden");
    dzEmpty.classList.remove("hidden");
    document.querySelectorAll(".gallery-item.active").forEach((g) => g.classList.remove("active"));
    actualizarBoton();
  }

  function actualizarBoton() {
    btnClassify.disabled = clasificando || !archivoActual || !modeloSeleccionado;
  }

  dropzone.addEventListener("click", (e) => {
    if (e.target.closest("#btn-clear")) return;
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) establecerArchivo(fileInput.files[0]);
  });

  btnSelectFile.addEventListener("click", () => fileInput.click());
  btnCamera.addEventListener("click", () => cameraInput.click());

  cameraInput.addEventListener("change", () => {
    if (cameraInput.files && cameraInput.files[0]) establecerArchivo(cameraInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );

  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) establecerArchivo(file);
  });

  btnClear.addEventListener("click", (e) => {
    e.stopPropagation();
    limpiarArchivo();
  });

  // ---- Clasificación ----
  btnClassify.addEventListener("click", clasificar);

  async function clasificar() {
    if (!archivoActual || !modeloSeleccionado || clasificando) return;

    clasificando = true;
    actualizarBoton();
    btnLabel.textContent = "Analizando...";
    btnSpinner.classList.remove("hidden");
    resultsEmpty.classList.add("hidden");
    resultsContent.classList.add("hidden");
    resultsLoading.classList.remove("hidden");

    const formData = new FormData();
    formData.append("file", archivoActual, archivoActual.name || "imagen.png");
    formData.append("modelo", modeloSeleccionado);

    try {
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error((data && data.detail) || "Error del servidor al clasificar la imagen.");
      }
      renderResultados(data);
    } catch (err) {
      mostrarError(err.message || "No se pudo conectar con el servidor.");
      resultsLoading.classList.add("hidden");
      resultsEmpty.classList.remove("hidden");
    } finally {
      clasificando = false;
      btnLabel.textContent = "Clasificar defecto";
      btnSpinner.classList.add("hidden");
      actualizarBoton();
    }
  }

  const MENSAJES_NIVEL = {
    alta: "Clasificación confiable.",
    moderada: "Confianza moderada.",
    baja:
      "Confianza baja — la imagen podría no corresponder al dominio de entrenamiento del modelo " +
      "(superficie de acero en escala de grises, estilo NEU Surface Defect Database).",
  };

  function renderResultados(data) {
    const pred = data.prediccion;

    $("pred-nombre").textContent = pred.nombre_es;
    $("pred-clase").textContent = pred.clase;
    $("pred-conf").textContent = (pred.confianza * 100).toFixed(1) + "%";
    $("pred-desc").textContent = pred.descripcion || "";
    $("pred-modelo").textContent = "Modelo: " + data.modelo_seleccionado;
    $("pred-tiempo").textContent = "Inferencia: " + data.tiempo_ms + " ms";

    // Badge de nivel de confianza (alta / moderada / baja)
    const nivel = data.nivel_confianza || "moderada";
    const confLevel = $("conf-level");
    confLevel.className = "conf-level " + nivel;
    $("conf-level-text").textContent = MENSAJES_NIVEL[nivel] || "";

    // Barras de probabilidad
    const barsContainer = $("prob-bars");
    barsContainer.innerHTML = "";
    data.probabilidades.forEach((p, i) => {
      const row = document.createElement("div");
      row.className = "prob-row" + (i === 0 ? " top" : "");
      row.innerHTML = `
        <span class="prob-name" title="${p.clase}">${p.nombre_es}</span>
        <div class="prob-track"><div class="prob-fill"></div></div>
        <span class="prob-pct">${(p.prob * 100).toFixed(1)}%</span>`;
      barsContainer.appendChild(row);
      // Anima el ancho tras insertar en el DOM.
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          row.querySelector(".prob-fill").style.width = Math.max(p.prob * 100, 0.5) + "%";
        })
      );
    });

    // Análisis Grad-CAM
    const gradcamCard = $("gradcam-card");
    if (data.gradcam) {
      $("gradcam-heatmap").src = data.gradcam.imagen_b64;
      gradcamCard.classList.remove("hidden");
    } else {
      gradcamCard.classList.add("hidden");
    }

    // Comparación de arquitecturas
    const compareGrid = $("compare-grid");
    compareGrid.innerHTML = "";
    const clases = data.comparacion.map((c) => c.clase);
    const consenso = clases.length > 1 && clases.every((c) => c === clases[0]);

    // Con desacuerdo, se marca como discrepante a quien se aparta de la mayoría.
    let claseMayoritaria = null;
    if (!consenso) {
      const conteo = {};
      clases.forEach((c) => (conteo[c] = (conteo[c] || 0) + 1));
      claseMayoritaria = Object.keys(conteo).reduce((a, b) => (conteo[a] >= conteo[b] ? a : b));
    }

    const consensusBanner = $("consensus-banner");
    if (consenso) {
      const nombreEsConsenso = data.comparacion[0].nombre_es;
      consensusBanner.textContent = "✓ Todos los modelos coinciden: " + nombreEsConsenso;
      consensusBanner.classList.remove("hidden");
    } else {
      consensusBanner.classList.add("hidden");
    }

    data.comparacion.forEach((c, i) => {
      const esSeleccionado = c.modelo === data.modelo_seleccionado;
      const discrepa = !consenso && c.clase !== claseMayoritaria;
      const nivelModelo = c.nivel_confianza || "moderada";
      const info = modelosInfo[c.modelo];
      const metaTexto = info
        ? `Acc. ${(info.accuracy * 100).toFixed(2)}% · ${info.parametros} params`
        : "";
      const card = document.createElement("div");
      card.className =
        "compare-card" + (esSeleccionado ? " selected-model" : "") + (discrepa ? " dissent" : "");
      card.style.animationDelay = (i * 60) + "ms";
      card.title = MENSAJES_NIVEL[nivelModelo] || "";
      card.innerHTML = `
        <div class="cc-model">${c.modelo}
          ${esSeleccionado ? '<span class="cc-tag">Activo</span>' : ""}
          ${discrepa ? '<span class="cc-tag dissent-tag">Difiere</span>' : ""}
        </div>
        <div class="cc-pred">${c.nombre_es}</div>
        <div class="cc-pred-tech">${c.clase}</div>
        <div class="cc-bar-row">
          <div class="cc-bar-track"><div class="cc-bar-fill nivel-${nivelModelo}"></div></div>
          <span class="cc-pct nivel-${nivelModelo}">${(c.confianza * 100).toFixed(1)}%</span>
        </div>
        <div class="cc-meta">${metaTexto}</div>`;
      compareGrid.appendChild(card);
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          card.querySelector(".cc-bar-fill").style.width = Math.max(c.confianza * 100, 0.5) + "%";
        })
      );
    });

    resultsLoading.classList.add("hidden");
    resultsContent.classList.remove("hidden");

    if (archivoActual) agregarHistorial(archivoActual, data);
  }

  // ---- Historial de predicciones (memoria de la sesión, máx. 5) ----
  function tiempoRelativo(timestamp) {
    const segundos = Math.max(0, Math.floor((Date.now() - timestamp) / 1000));
    if (segundos < 60) return `hace ${segundos} s`;
    const minutos = Math.floor(segundos / 60);
    return `hace ${minutos} min`;
  }

  function agregarHistorial(file, data) {
    const entrada = {
      file,
      thumbUrl: URL.createObjectURL(file),
      claseEs: data.prediccion.nombre_es,
      confianza: data.prediccion.confianza,
      nivel: data.nivel_confianza || "moderada",
      modelo: data.modelo_seleccionado,
      timestamp: Date.now(),
    };
    historial.unshift(entrada);
    if (historial.length > 5) {
      const eliminada = historial.pop();
      URL.revokeObjectURL(eliminada.thumbUrl);
    }
    renderHistorial();
  }

  function renderHistorial() {
    const section = $("section-historial");
    const row = $("history-row");
    if (!historial.length) {
      section.classList.add("hidden");
      return;
    }
    section.classList.remove("hidden");
    row.innerHTML = "";
    historial.forEach((h) => {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "history-item";
      item.innerHTML = `
        <img class="history-thumb" src="${h.thumbUrl}" alt="${h.claseEs}">
        <div class="history-info">
          <span class="history-clase">${h.claseEs}</span>
          <span class="history-conf nivel-${h.nivel}">${(h.confianza * 100).toFixed(1)}%</span>
          <span class="history-modelo">${h.modelo}</span>
          <span class="history-time">${tiempoRelativo(h.timestamp)}</span>
        </div>`;
      item.addEventListener("click", () => {
        seleccionarModelo(h.modelo);
        establecerArchivo(h.file, h.file.name);
        clasificar();
      });
      row.appendChild(item);
    });
  }

  // ---- Galería de ejemplos ----
  async function cargarEjemplos() {
    try {
      const res = await fetch("/api/ejemplos");
      if (!res.ok) return;
      const data = await res.json();
      const urls = data.ejemplos || [];
      if (!urls.length) return;

      const gallery = $("gallery");
      urls.forEach((url) => {
        const nombre = decodeURIComponent(url.split("/").pop());
        const item = document.createElement("button");
        item.type = "button";
        item.className = "gallery-item";
        item.title = nombre;
        item.innerHTML = `<img src="${url}" alt="${nombre}" loading="lazy">`;
        item.addEventListener("click", async () => {
          try {
            const imgRes = await fetch(url);
            const blob = await imgRes.blob();
            const file = new File([blob], nombre, { type: blob.type || "image/jpeg" });
            establecerArchivo(file, nombre);
            document.querySelectorAll(".gallery-item.active").forEach((g) => g.classList.remove("active"));
            item.classList.add("active");
            $("panel-clasificacion").scrollIntoView({ behavior: "smooth", block: "start" });
          } catch {
            mostrarError("No se pudo cargar la imagen de ejemplo.");
          }
        });
        gallery.appendChild(item);
      });
      $("section-ejemplos").classList.remove("hidden");
    } catch {
      /* sin galería: no es un error crítico */
    }
  }

  // ---- Inicio ----
  cargarModelos();
  cargarEjemplos();
})();
