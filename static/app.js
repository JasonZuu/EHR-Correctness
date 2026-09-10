// Annotation sessions, autosave, keyboard navigation and exports.
"use strict";

const state = {
  config: null,
  session: null,
  items: [],
  currentId: null,
  saveTimer: null,
  saving: false,
};

const $ = (selector) => document.querySelector(selector);
const setupView = $("#setupView");
const workspaceView = $("#workspaceView");

const ROLE_LABELS = {
  reviewer_1: "Independent reviewer",
};

const AUDIT_ERROR_TYPES = [
  ["missing_or_partial", "Missing label / only partly correct"],
  ["extra_or_wrong", "Extra label / incorrect diagnosis"],
  ["invalid_or_uncertain", "Invalid, contradictory or uncertain response"],
  ["other", "Other"],
];


function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function parseList(value) {
  if (!value) return [];
  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed) ? parsed : [String(parsed)];
  } catch {
    return String(value).split(/[,;]\s*/).filter(Boolean);
  }
}

function pills(values, kind = "") {
  const list = Array.isArray(values) ? values : parseList(values);
  if (!list.length) return '<span class="pill neutral">∅ · no target diagnosis</span>';
  return list.map((value) => `<span class="pill ${kind}">${esc(value)}</span>`).join("");
}

function toast(message, isError = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = `toast show${isError ? " error" : ""}`;
  clearTimeout(node._timer);
  node._timer = setTimeout(() => { node.className = "toast"; }, 2200);
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { message = (await response.json()).error || message; } catch {}
    throw new Error(message);
  }
  return response.json();
}

function selectedDatasetConfig() {
  return state.config.datasets.find((item) => item.id === $("#datasetSelect").value);
}

function fillDatasetOptions() {
  $("#datasetSelect").innerHTML = state.config.datasets
    .map((item) => `<option value="${esc(item.id)}">${esc(item.label)}</option>`)
    .join("");
  const prior = JSON.parse(localStorage.getItem("annotationSession") || "null");
  if (prior && state.config.datasets.some((item) => item.id === prior.dataset)) {
    $("#datasetSelect").value = prior.dataset;
    $("#modeSelect").value = prior.mode || "audit";
    $("#reviewerId").value = prior.reviewer_id || "";
  }
  updateModeAndRoles(prior?.role);
}

function updateModeAndRoles(preferredRole = null) {
  const dataset = selectedDatasetConfig();
  if (!dataset) return;
  const modeSelect = $("#modeSelect");
  [...modeSelect.options].forEach((option) => {
    option.disabled = !dataset.modes[option.value];
  });
  if (!dataset.modes[modeSelect.value]) {
    modeSelect.value = Object.keys(dataset.modes)[0];
  }
  const roles = dataset.modes[modeSelect.value].roles;
  $("#roleSelect").innerHTML = roles
    .map((role) => `<option value="${role}">${ROLE_LABELS[role]}</option>`)
    .join("");
  if (preferredRole && roles.includes(preferredRole)) $("#roleSelect").value = preferredRole;
  updateProtocolHint();
}

function updateProtocolHint() {
  const role = $("#roleSelect").value;
  const hints = {
    reviewer_1: "Review each response independently. Automatic correctness judgements are hidden.",
  };
  $("#protocolHint").textContent = hints[role] || "Natural-output review";
}

async function startSession(event) {
  event.preventDefault();
  const reviewerId = $("#reviewerId").value.trim();
  if (!reviewerId) return;
  const dataset = selectedDatasetConfig();
  state.session = {
    reviewer_id: reviewerId,
    dataset: dataset.id,
    dataset_label: dataset.label,
    mode: "audit",
    role: $("#roleSelect").value,
  };
  localStorage.setItem("annotationSession", JSON.stringify(state.session));
  try {
    const params = new URLSearchParams(state.session);
    const result = await api(`/api/items?${params}`);
    state.items = result.items;
    state.currentId = state.items[0]?._item_id || null;
    setupView.classList.add("hidden");
    workspaceView.classList.remove("hidden");
    $("#sessionDataset").textContent = state.session.dataset_label;
    $("#sessionMode").textContent = `Natural-output review · ${ROLE_LABELS[state.session.role]} · ${state.session.reviewer_id}`;
    initializeFilters();
    render();
  } catch (error) {
    toast(error.message, true);
  }
}

function initializeFilters() {
  $("#searchInput").value = "";
  $("#pendingOnly").checked = false;
}

function itemNeedsAttention(item) {
  if (item._annotation?.needs_followup) return true;
  if (item._status === "draft") return true;
  return item._status === "ambiguous";
}

function filteredItems() {
  const search = $("#searchInput").value.trim().toLowerCase();
  const pendingOnly = $("#pendingOnly").checked;
  return state.items.filter((item) => {
    if (search && !item._item_id.toLowerCase().includes(search)) return false;
    if (pendingOnly && !itemNeedsAttention(item)) return false;
    return true;
  });
}

function render() {
  const visible = filteredItems();
  if (state.currentId && !visible.some((item) => item._item_id === state.currentId)) {
    state.currentId = visible[0]?._item_id || null;
  }
  renderList(visible);
  renderProgress();
  if (!state.currentId) {
    $("#annotationCard").classList.add("hidden");
    $("#emptyState").classList.remove("hidden");
    return;
  }
  $("#annotationCard").classList.remove("hidden");
  $("#emptyState").classList.add("hidden");
  renderItem(currentItem());
}

function currentItem() {
  return state.items.find((item) => item._item_id === state.currentId);
}

function renderList(items) {
  $("#itemList").innerHTML = items.map((item) => {
    let statusClass = item._status === "draft" ? "" : "complete";
    if (item._annotation?.needs_followup || ["ambiguous", "edit", "uncertain"].includes(item._status)) statusClass = "flagged";
    if (item._status === "reject") statusClass = "rejected";
    return `<button class="item-row ${item._item_id === state.currentId ? "active" : ""}" data-item-id="${esc(item._item_id)}">
      <span class="status-dot ${statusClass}"></span>
      <span class="row-id">${esc(item._item_id)}</span>
      <span class="row-index">${item._index}</span>
    </button>`;
  }).join("");
  $("#itemList").querySelectorAll(".item-row").forEach((button) => {
    button.addEventListener("click", () => navigateTo(button.dataset.itemId));
  });
}

function renderProgress() {
  const recorded = state.items.filter((item) => item._status !== "draft").length;
  const total = state.items.length;
  const index = currentItem()?._index || 0;
  $("#progressText").textContent = `${recorded} / ${total} recorded`;
  $("#positionText").textContent = index ? `Item ${index} of ${total}` : "No item";
  $("#progressBar").style.width = `${total ? (recorded / total) * 100 : 0}%`;
}

function renderItem(item) {
  $("#itemId").textContent = item._item_id;
  $("#needsFollowup").checked = Boolean(item._annotation?.needs_followup);
  $("#itemType").textContent = `TEST SET · NATURAL OUTPUT · ${item.source_split}`;
  renderAuditSource(item);
  renderAuditForm(item._annotation || {});
  renderComparisons(item);
  bindFormEvents();
  renderProgress();
}

function renderAuditSource(item) {
  $("#sourceContent").innerHTML = `
    <div class="data-block"><span class="data-label">Current group</span><div class="pill-row"><span class="pill">${esc(item.dataset)}</span><span class="pill neutral">${esc(item.model)}</span></div></div>
    <div class="data-block"><span class="data-label">Task question</span><p class="data-value">${esc(item.task_question)}</p></div>
    <div class="data-block"><span class="data-label">Candidate label space</span><p class="data-value">${esc(item.candidate_label_space)}</p></div>
    <div class="data-block"><span class="data-label">Reference labels</span><div class="pill-row">${pills(parseList(item.gold_labels))}${pills(parseList(item.gold_canonical_names), "neutral")}</div></div>
    <div class="data-block"><span class="data-label">Model answer</span><p class="data-value answer-value">${esc(item.answer_text || "(empty answer)")}</p></div>
    <div class="data-block"><span class="data-label">Model reasoning</span><p class="data-value reasoning-value">${esc(item.reasoning_text || "(no reasoning text)")}</p></div>
    <div class="data-block"><span class="data-label">Raw model output</span><p class="data-value reasoning-value">${esc(item.raw_model_output || "(empty raw output)")}</p></div>`;
}


function decisionOption(name, value, label, checked, cssClass = "") {
  return `<label class="decision-option ${cssClass}"><input type="radio" name="${name}" value="${value}" ${checked ? "checked" : ""}><span>${label}</span></label>`;
}


function renderAuditForm(annotation) {
  const root = $("#auditForm");
  root.classList.remove("hidden");
  const decision = annotation.overall_correct_incorrect_ambiguous || "";
  const errorType = annotation.primary_error_type || "";
  root.innerHTML = `
    <section class="form-section">
      <h3>Overall judgement <span class="field-note">(keys 1–3)</span></h3>
      <div class="decision-grid">
        ${decisionOption("overall_correct_incorrect_ambiguous", "correct", "1 · Correct", decision === "correct")}
        ${decisionOption("overall_correct_incorrect_ambiguous", "incorrect", "2 · Incorrect", decision === "incorrect", "reject")}
        ${decisionOption("overall_correct_incorrect_ambiguous", "ambiguous", "3 · Cannot determine", decision === "ambiguous", "warn")}
      </div>
    </section>
    <section id="auditErrorSection" class="form-section ${decision === "incorrect" ? "" : "hidden"}">
      <h3>Primary error category <span class="field-note">(required; choose the single main category)</span></h3>
      <div class="decision-grid four">
        ${AUDIT_ERROR_TYPES.map(([value, label]) => decisionOption("primary_error_type", value, label, errorType === value)).join("")}
      </div>
    </section>
    <section class="form-section">
      <label class="field"><span>Notes <span class="field-note">(optional)</span></span><textarea name="notes" placeholder="Record the rationale or ambiguity only when useful">${esc(annotation.notes || "")}</textarea></label>
    </section>`;
}


function renderComparisons(item) {
  const panel = $("#comparisonPanel");
  if (state.session.role !== "adjudication") {
    panel.classList.add("hidden");
    return;
  }
  const records = item._reviewer_annotations || [];
  panel.classList.remove("hidden");
  panel.innerHTML = `<h3>Independent review records</h3><div class="comparison-grid">${records.length ? records.map((record) => `
    <div class="comparison-item"><strong>${esc(ROLE_LABELS[record.role])} · ${esc(record.reviewer_id)}</strong>
      <p>Decision: ${esc(record.status)}<br>Primary error: ${esc(record.annotation.primary_error_type || "—")}<br>Notes: ${esc(record.annotation.notes || "—")}</p>
    </div>`).join("") : '<p class="field-note">No saved independent review records were found.</p>'}</div>`;
}

function bindFormEvents() {
  $("#annotationForm").querySelectorAll("input, select, textarea").forEach((element) => {
    element.addEventListener("input", handleFormInput);
    element.addEventListener("change", handleFormInput);
  });
}

function collectAnnotation() {
  const root = $("#auditForm");
  const form = new FormData();
  root.querySelectorAll("input, select, textarea").forEach((element) => {
    if ((element.type === "radio" || element.type === "checkbox") && !element.checked) return;
    form.append(element.name, element.value);
  });
  const annotation = { needs_followup: $("#needsFollowup").checked };
  for (const [key, value] of form.entries()) {
    annotation[key] = value;
  }
  return annotation;
}

function annotationIsComplete(annotation) {
  const decision = annotation.overall_correct_incorrect_ambiguous;
  if (!decision) return false;
  return decision !== "incorrect" || Boolean(annotation.primary_error_type);
}

function localStatus(annotation) {
  return annotationIsComplete(annotation)
    ? annotation.overall_correct_incorrect_ambiguous
    : "draft";
}

function handleFormInput() {
  const item = currentItem();
  if (!item) return;
  const annotation = collectAnnotation();
  {
    const errorSection = $("#auditErrorSection");
    if (errorSection) {
      errorSection.classList.toggle(
        "hidden",
        annotation.overall_correct_incorrect_ambiguous !== "incorrect"
      );
    }
    if (annotation.overall_correct_incorrect_ambiguous !== "incorrect") {
      delete annotation.primary_error_type;
    }
  }
  item._annotation = annotation;
  item._status = localStatus(annotation);
  $("#saveState").textContent = "Unsaved";
  $("#saveState").className = "save-state saving";
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => persistItem(item, annotation), 550);
  renderList(filteredItems());
  renderProgress();
}

async function persistItem(item, annotation, silent = false) {
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  if (!item) return true;
  state.saving = true;
  $("#saveState").textContent = "Saving…";
  $("#saveState").className = "save-state saving";
  try {
    const result = await api("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: state.session.mode,
        dataset: state.session.dataset,
        role: state.session.role,
        reviewer_id: state.session.reviewer_id,
        item_id: item._item_id,
        annotation,
      }),
    });
    item._annotation = annotation;
    item._status = result.status;
    item._updated_at = result.updated_at;
    $("#saveState").textContent = "Saved";
    $("#saveState").className = "save-state";
    if (!silent) toast("Saved");
    renderList(filteredItems());
    renderProgress();
    return true;
  } catch (error) {
    $("#saveState").textContent = "Save failed";
    $("#saveState").className = "save-state error";
    toast(error.message, true);
    return false;
  } finally {
    state.saving = false;
  }
}

async function saveCurrent(silent = true) {
  const item = currentItem();
  if (!item) return true;
  return persistItem(item, collectAnnotation(), silent);
}

function scrollReviewToTop() {
  $("#annotationCard").scrollIntoView({ block: "start" });
}

async function navigateTo(itemId) {
  if (itemId === state.currentId) return;
  const annotation = collectAnnotation();
  if (annotation.overall_correct_incorrect_ambiguous === "incorrect"
      && !annotation.primary_error_type) {
    toast("Choose a primary error category for an incorrect response", true);
    return;
  }
  if (!(await persistItem(currentItem(), annotation, true))) return;
  state.currentId = itemId;
  render();
  scrollReviewToTop();
}

async function move(direction) {
  const visible = filteredItems();
  if (!visible.length) return;
  const index = visible.findIndex((item) => item._item_id === state.currentId);
  const target = visible[Math.max(0, Math.min(visible.length - 1, index + direction))];
  if (target) await navigateTo(target._item_id);
}

async function saveAndNext() {
  const item = currentItem();
  if (!item) return;
  const annotation = collectAnnotation();
  const decision = annotation.overall_correct_incorrect_ambiguous;
  if (!decision) {
    toast("Choose an overall judgement first", true);
    return;
  }
  if (decision === "incorrect" && !annotation.primary_error_type) {
    toast("Choose a primary error category for an incorrect response", true);
    return;
  }
  if (!(await persistItem(item, annotation, true))) return;
  const visible = filteredItems();
  let target = visible.find((entry) => entry._index > item._index);
  if (!target) target = state.items.find((entry) => entry._status === "draft");
  if (target) {
    state.currentId = target._item_id;
    render();
    scrollReviewToTop();
  } else {
    toast("All items in this task have been recorded");
  }
}

function chooseDecision(number) {
  const name = "overall_correct_incorrect_ambiguous";
  const radios = [...document.querySelectorAll(`input[name="${name}"]`)];
  const target = radios[number - 1];
  if (target) {
    target.checked = true;
    target.dispatchEvent(new Event("change", { bubbles: true }));
  }
}

function exportCsv() {
  const params = new URLSearchParams(state.session);
  window.location.href = `/api/export.csv?${params}`;
}

async function backToSetup() {
  await saveCurrent(true);
  workspaceView.classList.add("hidden");
  setupView.classList.remove("hidden");
}

function bindGlobalEvents() {
  $("#setupForm").addEventListener("submit", startSession);
  $("#datasetSelect").addEventListener("change", () => updateModeAndRoles());
  $("#modeSelect").addEventListener("change", () => updateModeAndRoles());
  $("#roleSelect").addEventListener("change", updateProtocolHint);
  $("#backToSetup").addEventListener("click", backToSetup);
  $("#exportButton").addEventListener("click", exportCsv);
  $("#previousButton").addEventListener("click", () => move(-1));
  $("#saveNextButton").addEventListener("click", saveAndNext);
  $("#needsFollowup").addEventListener("change", handleFormInput);
  [$("#searchInput"), $("#pendingOnly")].forEach((element) => {
    element.addEventListener("input", render);
    element.addEventListener("change", render);
  });
  document.addEventListener("keydown", (event) => {
    if (workspaceView.classList.contains("hidden")) return;
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      saveAndNext();
      return;
    }
    const editable = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)
      || document.activeElement?.isContentEditable;
    if (editable) return;
    if (["1", "2", "3"].includes(event.key)) chooseDecision(Number(event.key));
    if (event.key.toLowerCase() === "j") move(1);
    if (event.key.toLowerCase() === "k") move(-1);
  });
}

async function initialize() {
  bindGlobalEvents();
  try {
    state.config = await api("/api/config");
    if (!state.config.datasets.length) throw new Error("No datasets are available for review");
    fillDatasetOptions();
  } catch (error) {
    toast(error.message, true);
    $("#protocolHint").textContent = `Could not load the application: ${error.message}`;
  }
}

initialize();
