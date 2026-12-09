"use strict";

const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

const state = {
  activeMatchId: null,
  activeSessionId: null,
  activeQuestions: [],
  lastFocusTrigger: null,
  previewUrl: null,
};

function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined && text !== null && text !== "") {
    node.textContent = String(text);
  }
  return node;
}

function formatDateTime(isoString) {
  if (!isoString) return "Unknown time";
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return String(isoString);
  return parsed.toLocaleString();
}

function setDefaultEventTime() {
  const input = document.getElementById("item-event-time");
  if (!input || input.value) return;
  const now = new Date();
  const tzOffsetMs = now.getTimezoneOffset() * 60000;
  const localIso = new Date(now.getTime() - tzOffsetMs).toISOString().slice(0, 16);
  input.value = localIso;
}

function announceStatus(message) {
  const statusBanner = document.getElementById("status-banner");
  const errorBanner = document.getElementById("error-banner");
  if (errorBanner) {
    errorBanner.classList.add("hidden");
    errorBanner.textContent = "";
  }
  if (statusBanner) {
    statusBanner.textContent = message;
    statusBanner.classList.remove("hidden");
  }
}

function announceError(message) {
  const statusBanner = document.getElementById("status-banner");
  const errorBanner = document.getElementById("error-banner");
  if (statusBanner) {
    statusBanner.classList.add("hidden");
    statusBanner.textContent = "";
  }
  if (errorBanner) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("hidden");
  }
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  let payload = null;
  if (contentType.includes("application/json")) {
    payload = await response.json();
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    if (payload && typeof payload.detail === "string") {
      detail = payload.detail;
    } else if (payload && Array.isArray(payload.detail)) {
      detail = payload.detail
        .map((err) => {
          const loc = Array.isArray(err.loc) ? err.loc.join(".") : "input";
          return `${loc}: ${err.msg}`;
        })
        .join("; ");
    }
    throw new Error(detail);
  }

  return payload;
}

function clearImagePreview() {
  const fileInput = document.getElementById("item-image");
  const previewBox = document.getElementById("image-preview-box");
  const previewImg = document.getElementById("image-preview-img");
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
  if (fileInput) fileInput.value = "";
  if (previewImg) previewImg.removeAttribute("src");
  if (previewBox) {
    previewBox.classList.add("hidden");
    previewBox.classList.remove("flex");
  }
}

function validateSelectedImage(file) {
  if (!file) return true;
  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    announceError("Unsupported image format. Please choose a JPEG, PNG, or WEBP file.");
    return false;
  }
  if (file.size === 0) {
    announceError("Selected image file is empty.");
    return false;
  }
  if (file.size >= MAX_IMAGE_BYTES) {
    announceError("Image exceeds the 4 MB limit. Please upload an image strictly under 4 MB.");
    return false;
  }
  return true;
}

async function loadHealth() {
  const badge = document.getElementById("gemini-status-badge");
  if (!badge) return;
  try {
    const data = await fetchJson("/api/health");
    if (data.gemini_configured) {
      badge.textContent = `AI Ready: ${data.model}`;
      badge.className =
        "inline-flex items-center rounded-full border border-emerald-400 bg-emerald-900 px-3 py-1.5 text-xs font-bold text-white";
    } else {
      badge.textContent = `Missing GEMINI_API_KEY in .env (${data.model})`;
      badge.className =
        "inline-flex items-center rounded-full border border-rose-400 bg-rose-900 px-3 py-1.5 text-xs font-bold text-white";
    }
  } catch (err) {
    badge.textContent = "Backend unreachable";
    badge.className =
      "inline-flex items-center rounded-full border border-rose-400 bg-rose-900 px-3 py-1.5 text-xs font-bold text-white";
  }
}

function buildTagList(items, badgeClass) {
  const wrapper = el("div", "flex flex-wrap gap-1.5");
  for (const item of items) {
    wrapper.appendChild(el("span", badgeClass, item));
  }
  return wrapper;
}

function renderItems(items) {
  const grid = document.getElementById("items-grid");
  if (!grid) return;

  if (!items.length) {
    const empty = el(
      "p",
      "col-span-full rounded-lg border-2 border-dashed border-slate-300 bg-slate-50 p-6 text-center text-sm font-medium text-slate-700",
      "No reports match this filter yet. Submit a lost or found item above to begin."
    );
    grid.replaceChildren(empty);
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const item of items) {
    const card = el(
      "article",
      "flex flex-col justify-between rounded-xl border-2 border-slate-300 bg-slate-50 p-4 shadow-sm"
    );

    const top = el("div", "space-y-3");

    const badgeRow = el("div", "flex flex-wrap items-center justify-between gap-2");
    const typeClass =
      item.report_type === "lost"
        ? "rounded-md bg-rose-800 px-2.5 py-1 text-xs font-extrabold uppercase text-white"
        : "rounded-md bg-emerald-800 px-2.5 py-1 text-xs font-extrabold uppercase text-white";
    badgeRow.appendChild(el("span", typeClass, item.report_type));

    const statusBadgeClass =
      item.status === "recovered"
        ? "rounded-md bg-teal-900 px-2.5 py-1 text-xs font-bold uppercase text-white"
        : item.status === "matched"
        ? "rounded-md bg-indigo-800 px-2.5 py-1 text-xs font-bold uppercase text-white"
        : "rounded-md bg-slate-800 px-2.5 py-1 text-xs font-bold uppercase text-white";
    badgeRow.appendChild(el("span", statusBadgeClass, item.status));
    top.appendChild(badgeRow);

    if (item.has_image && typeof item.image_url === "string" && item.image_url.startsWith("/api/items/")) {
      const img = document.createElement("img");
      img.src = item.image_url;
      img.alt = `Evidence photo for ${item.title}`;
      img.className = "h-44 w-full rounded-lg border border-slate-300 object-cover bg-white";
      top.appendChild(img);
    }

    const title = el("h3", "text-base font-extrabold text-slate-950", `#${item.id}: ${item.title}`);
    top.appendChild(title);

    top.appendChild(el("p", "text-sm text-slate-800", item.description));

    const metaList = el("dl", "space-y-1 rounded-lg border border-slate-300 bg-white p-3 text-xs");
    const metaRows = [
      ["Location", item.location],
      ["Event Time", formatDateTime(item.event_time)],
      ["Reporter", item.reporter_name],
      ["AI Category", `${item.intake_analysis.category} (${item.intake_analysis.item_label})`],
      ["Condition", item.intake_analysis.condition],
    ];
    if (item.intake_analysis.brand_or_model) {
      metaRows.push(["Brand / Model", item.intake_analysis.brand_or_model]);
    }
    for (const [term, val] of metaRows) {
      const row = el("div", "flex justify-between gap-2");
      row.appendChild(el("dt", "font-bold text-slate-700", `${term}:`));
      row.appendChild(el("dd", "text-right font-medium text-slate-950", val));
      metaList.appendChild(row);
    }
    top.appendChild(metaList);

    const summaryBox = el("div", "rounded-lg border border-indigo-200 bg-indigo-50 p-3 text-xs");
    summaryBox.appendChild(el("p", "font-bold text-indigo-950", "Agent A Visual & Intake Summary"));
    summaryBox.appendChild(el("p", "mt-1 text-slate-900", item.intake_analysis.visual_summary));
    if (item.intake_analysis.primary_colors.length) {
      const colorWrap = el("div", "mt-2");
      colorWrap.appendChild(
        buildTagList(
          item.intake_analysis.primary_colors,
          "rounded bg-slate-900 px-2 py-0.5 text-[11px] font-semibold text-white"
        )
      );
      summaryBox.appendChild(colorWrap);
    }
    top.appendChild(summaryBox);
    card.appendChild(top);

    const footer = el("div", "mt-3 border-t border-slate-300 pt-2 flex items-center justify-between text-xs");
    footer.appendChild(
      el(
        "span",
        item.has_private_details
          ? "font-bold text-amber-950 bg-amber-200 px-2 py-0.5 rounded"
          : "font-medium text-slate-700",
        item.has_private_details ? "Private Verification Lock Active" : "No Private Secrets Provided"
      )
    );
    footer.appendChild(el("span", "text-slate-700", `#${item.id}`));
    card.appendChild(footer);

    fragment.appendChild(card);
  }

  grid.replaceChildren(fragment);
}

function renderMatchSide(label, badgeClass, item) {
  const box = el("div", "rounded-lg border border-slate-300 bg-white p-3 space-y-2");
  const header = el("div", "flex items-center justify-between gap-2");
  header.appendChild(el("span", badgeClass, label));
  header.appendChild(el("span", "text-xs font-bold text-slate-700", `Report #${item.id}`));
  box.appendChild(header);

  if (item.has_image && typeof item.image_url === "string" && item.image_url.startsWith("/api/items/")) {
    const img = document.createElement("img");
    img.src = item.image_url;
    img.alt = `${label} item photo: ${item.title}`;
    img.className = "h-32 w-full rounded border border-slate-300 object-cover";
    box.appendChild(img);
  }

  box.appendChild(el("h4", "text-sm font-extrabold text-slate-950", item.title));
  box.appendChild(el("p", "text-xs text-slate-800", item.description));
  box.appendChild(
    el("p", "text-xs font-semibold text-slate-700", `${item.location} · ${formatDateTime(item.event_time)}`)
  );
  return box;
}

function renderMatches(matches) {
  const container = document.getElementById("matches-list");
  if (!container) return;

  if (!matches.length) {
    const empty = el(
      "p",
      "rounded-lg border-2 border-dashed border-slate-300 bg-slate-50 p-6 text-center text-sm font-medium text-slate-700",
      "No detective matches found yet. Report both a lost item and a corresponding found item to trigger Agent B."
    );
    container.replaceChildren(empty);
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const match of matches) {
    const article = el(
      "article",
      "rounded-xl border-2 border-slate-300 bg-slate-50 p-5 space-y-4 shadow-sm"
    );

    const header = el("div", "flex flex-wrap items-center justify-between gap-3");
    const leftTitle = el("div", "flex flex-wrap items-center gap-2");
    leftTitle.appendChild(el("h3", "text-base font-extrabold text-slate-950", `Case Match #${match.id}`));

    const statusBadgeClass =
      match.status === "verified"
        ? "rounded-md bg-teal-900 px-2.5 py-1 text-xs font-extrabold uppercase text-white"
        : match.status === "verifying"
        ? "rounded-md bg-amber-300 px-2.5 py-1 text-xs font-extrabold uppercase text-slate-950"
        : "rounded-md bg-indigo-900 px-2.5 py-1 text-xs font-extrabold uppercase text-white";
    leftTitle.appendChild(el("span", statusBadgeClass, match.status));
    header.appendChild(leftTitle);

    const scorePill = el(
      "span",
      "rounded-full bg-slate-950 px-3 py-1 text-xs font-extrabold text-amber-300",
      `${match.confidence_score}% Confidence`
    );
    header.appendChild(scorePill);
    article.appendChild(header);

    const scoreGrid = el("div", "grid grid-cols-3 gap-2 text-center text-xs");
    const subScores = [
      ["Visual & Features", `${match.visual_similarity_score}%`],
      ["Location Proximity", `${match.location_proximity_score}%`],
      ["Timeline Plausibility", `${match.temporal_plausibility_score}%`],
    ];
    for (const [label, val] of subScores) {
      const cell = el("div", "rounded-lg border border-slate-300 bg-white p-2");
      cell.appendChild(el("p", "font-semibold text-slate-700", label));
      cell.appendChild(el("p", "mt-0.5 text-sm font-extrabold text-slate-950", val));
      scoreGrid.appendChild(cell);
    }
    article.appendChild(scoreGrid);

    const pairGrid = el("div", "grid gap-4 md:grid-cols-2");
    pairGrid.appendChild(
      renderMatchSide(
        "LOST",
        "rounded bg-rose-800 px-2 py-0.5 text-[11px] font-extrabold text-white",
        match.lost_item
      )
    );
    pairGrid.appendChild(
      renderMatchSide(
        "FOUND",
        "rounded bg-emerald-800 px-2 py-0.5 text-[11px] font-extrabold text-white",
        match.found_item
      )
    );
    article.appendChild(pairGrid);

    const reasoningBox = el("div", "rounded-lg border border-slate-300 bg-white p-3 space-y-2 text-xs");
    reasoningBox.appendChild(el("p", "font-extrabold text-slate-950", "Detective Reasoning"));
    reasoningBox.appendChild(el("p", "text-slate-800", match.detective_reasoning));

    if (match.matching_signals.length) {
      const sigTitle = el("p", "font-bold text-emerald-950 pt-1", "Matching Signals:");
      const sigList = el("ul", "list-disc pl-5 space-y-0.5 text-slate-800");
      for (const s of match.matching_signals) {
        sigList.appendChild(el("li", "", s));
      }
      reasoningBox.appendChild(sigTitle);
      reasoningBox.appendChild(sigList);
    }

    if (match.conflicting_signals.length) {
      const confTitle = el("p", "font-bold text-amber-950 pt-1", "Notes / Discrepancies:");
      const confList = el("ul", "list-disc pl-5 space-y-0.5 text-slate-800");
      for (const c of match.conflicting_signals) {
        confList.appendChild(el("li", "", c));
      }
      reasoningBox.appendChild(confTitle);
      reasoningBox.appendChild(confList);
    }
    article.appendChild(reasoningBox);

    const actionRow = el("div", "flex flex-wrap items-center justify-end gap-3");
    if (match.status === "verified") {
      actionRow.appendChild(
        el(
          "span",
          "rounded-lg bg-teal-900 px-4 py-2 text-xs font-extrabold text-white",
          "Ownership Verified & Recovery Issued"
        )
      );
    } else if (match.status === "rejected") {
      actionRow.appendChild(
        el(
          "span",
          "rounded-lg bg-slate-700 px-4 py-2 text-xs font-bold text-white",
          "Closed (Item Recovered Elsewhere)"
        )
      );
    } else {
      const verifyBtn = el(
        "button",
        "rounded-lg bg-slate-950 px-4 py-2 text-sm font-bold text-white hover:bg-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400 focus-visible:ring-offset-2",
        "Start Ownership Verification (Agent C)"
      );
      verifyBtn.type = "button";
      verifyBtn.addEventListener("click", (evt) => openVerificationDialog(match.id, evt.currentTarget));
      actionRow.appendChild(verifyBtn);
    }
    article.appendChild(actionRow);

    fragment.appendChild(article);
  }

  container.replaceChildren(fragment);
}

function renderNotifications(notifications) {
  const container = document.getElementById("notifications-list");
  const pill = document.getElementById("unread-alerts-pill");
  const unreadCount = notifications.filter((n) => !n.is_read).length;

  if (pill) {
    pill.textContent = `${unreadCount} Unread Recovery Alert${unreadCount === 1 ? "" : "s"}`;
  }

  if (!container) return;
  if (!notifications.length) {
    const empty = el(
      "p",
      "rounded-lg border-2 border-dashed border-slate-300 bg-slate-50 p-5 text-center text-sm font-medium text-slate-700",
      "No recovery notifications yet. Verified matches will generate pickup alerts here."
    );
    container.replaceChildren(empty);
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const note of notifications) {
    const card = el(
      "article",
      note.is_read
        ? "rounded-xl border-2 border-slate-300 bg-slate-50 p-4 space-y-2"
        : "rounded-xl border-2 border-teal-800 bg-teal-50 p-4 space-y-2"
    );

    const top = el("div", "flex flex-wrap items-center justify-between gap-2");
    top.appendChild(el("h3", "text-base font-extrabold text-slate-950", note.title));
    top.appendChild(
      el(
        "span",
        "rounded-md bg-slate-950 px-2.5 py-1 text-xs font-extrabold text-amber-300",
        `Recovery Code: ${note.recovery_code}`
      )
    );
    card.appendChild(top);

    card.appendChild(el("p", "text-sm font-medium text-slate-900", note.message));
    card.appendChild(
      el("p", "text-xs font-semibold text-slate-800", `Handoff Guidance: ${note.handoff_instructions}`)
    );

    const bottom = el("div", "flex flex-wrap items-center justify-between gap-2 pt-2 text-xs text-slate-700");
    bottom.appendChild(
      el(
        "span",
        "font-semibold",
        `Claimant: ${note.claimant_name} · Finder: ${note.finder_name} · ${formatDateTime(note.created_at)}`
      )
    );

    if (!note.is_read) {
      const readBtn = el(
        "button",
        "rounded-md border-2 border-slate-950 bg-white px-3 py-1 text-xs font-bold text-slate-950 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400",
        "Mark as Read"
      );
      readBtn.type = "button";
      readBtn.addEventListener("click", async () => {
        try {
          await fetchJson(`/api/notifications/${note.id}/read`, { method: "POST" });
          await refreshNotifications();
          announceStatus("Recovery notification marked as read.");
        } catch (err) {
          announceError(err.message);
        }
      });
      bottom.appendChild(readBtn);
    } else {
      bottom.appendChild(el("span", "font-bold text-slate-700", "Read"));
    }

    card.appendChild(bottom);
    fragment.appendChild(card);
  }

  container.replaceChildren(fragment);
}

async function refreshItems() {
  const filter = document.getElementById("items-type-filter");
  const reportType = filter ? filter.value : "";
  const url = reportType ? `/api/items?report_type=${encodeURIComponent(reportType)}` : "/api/items";
  const items = await fetchJson(url);
  renderItems(items);
}

async function refreshMatches() {
  const filter = document.getElementById("match-status-filter");
  const statusVal = filter ? filter.value : "";
  const url = statusVal ? `/api/matches?status=${encodeURIComponent(statusVal)}` : "/api/matches";
  const matches = await fetchJson(url);
  renderMatches(matches);
}

async function refreshNotifications() {
  const notifications = await fetchJson("/api/notifications");
  renderNotifications(notifications);
}

async function refreshAll() {
  await Promise.all([refreshItems(), refreshMatches(), refreshNotifications()]);
}

function setVerifyFeedback(message, isError = false) {
  const box = document.getElementById("verify-feedback");
  if (!box) return;
  box.textContent = message;
  box.classList.remove("hidden", "border-emerald-800", "bg-emerald-50", "text-emerald-950", "border-rose-800", "bg-rose-50", "text-rose-950");
  if (isError) {
    box.classList.add("border-rose-800", "bg-rose-50", "text-rose-950");
  } else {
    box.classList.add("border-emerald-800", "bg-emerald-50", "text-emerald-950");
  }
}

function closeVerificationDialog() {
  const dialog = document.getElementById("verify-dialog");
  if (dialog && dialog.open) {
    dialog.close();
  }
  if (state.lastFocusTrigger && typeof state.lastFocusTrigger.focus === "function") {
    state.lastFocusTrigger.focus();
  }
}

async function openVerificationDialog(matchId, triggerButton) {
  const dialog = document.getElementById("verify-dialog");
  const instructionsEl = document.getElementById("verify-instructions");
  const questionsContainer = document.getElementById("verify-questions-container");
  const feedbackEl = document.getElementById("verify-feedback");
  const submitBtn = document.getElementById("submit-verify-btn");
  if (!dialog || !instructionsEl || !questionsContainer) return;

  state.activeMatchId = matchId;
  state.activeSessionId = null;
  state.activeQuestions = [];
  state.lastFocusTrigger = triggerButton || null;

  if (feedbackEl) {
    feedbackEl.classList.add("hidden");
    feedbackEl.textContent = "";
  }
  instructionsEl.textContent = "Agent C is preparing non-leaking ownership questions from private details...";
  questionsContainer.replaceChildren(
    el("p", "text-sm font-medium text-slate-700", "Loading verification challenge...")
  );
  if (submitBtn) submitBtn.disabled = true;

  dialog.showModal();

  try {
    const challenge = await fetchJson(`/api/matches/${matchId}/verify/questions`, {
      method: "POST",
    });
    state.activeSessionId = challenge.session_id;
    state.activeQuestions = challenge.questions;
    instructionsEl.textContent = challenge.instructions;

    const fragment = document.createDocumentFragment();
    for (const q of challenge.questions) {
      const wrapper = el("div", "rounded-lg border border-slate-300 bg-slate-50 p-3 space-y-2");
      const inputId = `verify-answer-${q.question_id}`;

      const badge = el(
        "span",
        "inline-block rounded bg-slate-900 px-2 py-0.5 text-[11px] font-bold text-amber-300",
        q.focus_area
      );
      wrapper.appendChild(badge);

      const label = el("label", "block text-sm font-bold text-slate-950", q.question);
      label.setAttribute("for", inputId);
      wrapper.appendChild(label);

      const textarea = document.createElement("textarea");
      textarea.id = inputId;
      textarea.name = q.question_id;
      textarea.rows = 2;
      textarea.required = true;
      textarea.maxLength = 500;
      textarea.placeholder = "Enter your specific answer...";
      textarea.className =
        "w-full rounded-lg border-2 border-slate-500 bg-white px-3 py-2 text-sm text-slate-950 focus:border-slate-950 focus:outline-none focus:ring-2 focus:ring-amber-400";
      wrapper.appendChild(textarea);

      fragment.appendChild(wrapper);
    }

    questionsContainer.replaceChildren(fragment);
    if (submitBtn) submitBtn.disabled = false;
    announceStatus(`Ownership verification questions ready for Match #${matchId}.`);
  } catch (err) {
    questionsContainer.replaceChildren();
    setVerifyFeedback(err.message, true);
    announceError(err.message);
  }
}

async function handleVerifySubmit(event) {
  event.preventDefault();
  if (!state.activeMatchId || !state.activeSessionId) return;

  const submitBtn = document.getElementById("submit-verify-btn");
  const claimantName = document.getElementById("claimant-name").value.trim();
  const claimantContact = document.getElementById("claimant-contact").value.trim();

  const answers = [];
  for (const q of state.activeQuestions) {
    const input = document.getElementById(`verify-answer-${q.question_id}`);
    const val = input ? input.value.trim() : "";
    if (!val) {
      setVerifyFeedback("Please answer every verification question before submitting.", true);
      return;
    }
    answers.push({ question_id: q.question_id, answer: val });
  }

  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.textContent = "Validating with Agent C...";
  }

  try {
    const result = await fetchJson(`/api/matches/${state.activeMatchId}/verify/submit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.activeSessionId,
        claimant_name: claimantName,
        claimant_contact: claimantContact,
        answers,
      }),
    });

    if (result.verified) {
      const code = result.notification ? ` Recovery Code: ${result.notification.recovery_code}.` : "";
      setVerifyFeedback(
        `Verified (${result.confidence_score}% confidence)! ${result.evaluation_summary}${code}`,
        false
      );
      announceStatus(`Ownership verified for Match #${state.activeMatchId}! Recovery alert generated.`);
      await refreshAll();
    } else {
      setVerifyFeedback(
        `Verification not passed (${result.confidence_score}% confidence): ${result.evaluation_summary}`,
        true
      );
      announceStatus("Ownership verification did not pass. Review your details and try again.");
      if (submitBtn) submitBtn.disabled = false;
    }
  } catch (err) {
    setVerifyFeedback(err.message, true);
    announceError(err.message);
    if (submitBtn) submitBtn.disabled = false;
  } finally {
    if (submitBtn) {
      submitBtn.textContent = "Verify My Ownership";
    }
  }
}

async function handleReportSubmit(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const submitBtn = document.getElementById("submit-report-btn");
  const imageInput = document.getElementById("item-image");
  const file = imageInput && imageInput.files ? imageInput.files[0] : null;

  if (!validateSelectedImage(file)) {
    return;
  }

  const formData = new FormData(form);
  if (!file) {
    formData.delete("image");
  }

  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.textContent = "Running Agent A & Agent B...";
  }
  announceStatus("Submitting report to Intake & Vision Agent and scanning for detective matches...");

  try {
    const result = await fetchJson("/api/items", {
      method: "POST",
      body: formData,
    });

    form.reset();
    clearImagePreview();
    setDefaultEventTime();
    await refreshAll();
    announceStatus(result.message);
  } catch (err) {
    announceError(err.message);
  } finally {
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.textContent = "Submit to Detective Pipeline";
    }
  }
}

function wireEvents() {
  const reportForm = document.getElementById("report-form");
  if (reportForm) {
    reportForm.addEventListener("submit", handleReportSubmit);
  }

  const imageInput = document.getElementById("item-image");
  if (imageInput) {
    imageInput.addEventListener("change", () => {
      const file = imageInput.files ? imageInput.files[0] : null;
      if (!file) {
        clearImagePreview();
        return;
      }
      if (!validateSelectedImage(file)) {
        clearImagePreview();
        return;
      }
      if (state.previewUrl) {
        URL.revokeObjectURL(state.previewUrl);
      }
      state.previewUrl = URL.createObjectURL(file);
      const previewImg = document.getElementById("image-preview-img");
      const previewBox = document.getElementById("image-preview-box");
      if (previewImg) previewImg.src = state.previewUrl;
      if (previewBox) {
        previewBox.classList.remove("hidden");
        previewBox.classList.add("flex");
      }
    });
  }

  const clearImgBtn = document.getElementById("clear-image-btn");
  if (clearImgBtn) {
    clearImgBtn.addEventListener("click", clearImagePreview);
  }

  const itemsFilter = document.getElementById("items-type-filter");
  if (itemsFilter) {
    itemsFilter.addEventListener("change", () => {
      refreshItems().catch((err) => announceError(err.message));
    });
  }

  const matchFilter = document.getElementById("match-status-filter");
  if (matchFilter) {
    matchFilter.addEventListener("change", () => {
      refreshMatches().catch((err) => announceError(err.message));
    });
  }

  const rescanBtn = document.getElementById("rescan-btn");
  if (rescanBtn) {
    rescanBtn.addEventListener("click", async () => {
      rescanBtn.disabled = true;
      rescanBtn.textContent = "Scanning...";
      try {
        const res = await fetchJson("/api/matches/scan", { method: "POST" });
        await refreshMatches();
        announceStatus(`Detective scan finished. Evaluated active reports (${res.matches_found} match(es) confirmed).`);
      } catch (err) {
        announceError(err.message);
      } finally {
        rescanBtn.disabled = false;
        rescanBtn.textContent = "Re-Run Detective Scan";
      }
    });
  }

  const verifyForm = document.getElementById("verify-form");
  if (verifyForm) {
    verifyForm.addEventListener("submit", handleVerifySubmit);
  }

  const closeBtn = document.getElementById("close-verify-dialog-btn");
  if (closeBtn) closeBtn.addEventListener("click", closeVerificationDialog);

  const cancelBtn = document.getElementById("cancel-verify-btn");
  if (cancelBtn) cancelBtn.addEventListener("click", closeVerificationDialog);

  const dialog = document.getElementById("verify-dialog");
  if (dialog) {
    dialog.addEventListener("cancel", (evt) => {
      evt.preventDefault();
      closeVerificationDialog();
    });
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  setDefaultEventTime();
  wireEvents();
  await loadHealth();
  try {
    await refreshAll();
  } catch (err) {
    announceError(err.message);
  }
});
