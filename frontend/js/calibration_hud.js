/**
 * StageLens 成员 1 前端组件：3 秒个人基线校准动态引导层 & 实时视线/表情 HUD 状态灯
 * 零外部依赖（无需 Node.js / 构建工具），同时兼容 <script> 全局挂载与模块化环境。
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    const exported = factory();
    root.CalibrationHUD = exported.CalibrationHUD;
    root.StageLensCalibrationHUD = exported;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const STYLE_ID = "stagelens-calibration-hud-styles";
  const RING_RADIUS = 52;
  const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

  const DEFAULT_STYLES = `
.sl-hud-host { position: relative; }
.sl-hud-bar {
  position: absolute; top: 12px; left: 12px; right: 12px; z-index: 20;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 8px; pointer-events: none; font-family: "Microsoft YaHei", system-ui, -apple-system, sans-serif;
}
.sl-hud-group { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.sl-hud-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 11px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
  color: #f8fafc; background: rgba(15, 23, 42, 0.76);
  border: 1px solid rgba(148, 163, 184, 0.28);
  backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.22);
  transition: background-color 0.2s ease, border-color 0.2s ease;
}
.sl-hud-pill--btn { pointer-events: auto; cursor: pointer; }
.sl-hud-pill--btn:hover { background: rgba(30, 41, 59, 0.92); border-color: rgba(147, 197, 253, 0.6); }
.sl-hud-dot {
  width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
  background: #94a3b8; box-shadow: 0 0 6px currentColor;
}
.sl-tone-good .sl-hud-dot { background: #22c55e; color: #22c55e; }
.sl-tone-good { border-color: rgba(34, 197, 94, 0.45); }
.sl-tone-info .sl-hud-dot { background: #38bdf8; color: #38bdf8; }
.sl-tone-info { border-color: rgba(56, 189, 248, 0.45); }
.sl-tone-warn .sl-hud-dot { background: #f59e0b; color: #f59e0b; }
.sl-tone-warn { background: rgba(69, 26, 3, 0.82); border-color: rgba(245, 158, 11, 0.65); }
.sl-tone-danger .sl-hud-dot { background: #ef4444; color: #ef4444; }
.sl-tone-danger { background: rgba(69, 10, 10, 0.84); border-color: rgba(239, 68, 68, 0.72); }
.sl-tone-muted .sl-hud-dot { background: #94a3b8; color: #94a3b8; }

.sl-cal-overlay {
  position: absolute; inset: 0; z-index: 35;
  display: flex; align-items: center; justify-content: center;
  background: rgba(15, 23, 42, 0.68);
  backdrop-filter: blur(4px); -webkit-backdrop-filter: blur(4px);
  opacity: 1; transition: opacity 0.22s ease;
  font-family: "Microsoft YaHei", system-ui, -apple-system, sans-serif;
}
.sl-cal-overlay.sl-hidden { opacity: 0; pointer-events: none; }
.sl-cal-card {
  width: min(360px, 90%); padding: 22px 20px 18px; border-radius: 16px;
  background: rgba(15, 23, 42, 0.92); color: #f8fafc; text-align: center;
  border: 1px solid rgba(148, 163, 184, 0.26);
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.42);
}
.sl-cal-title { margin: 0 0 4px; font-size: 16px; font-weight: 700; color: #ffffff; }
.sl-cal-sub { margin: 0 0 14px; font-size: 12.5px; color: #cbd5e1; line-height: 1.45; }
.sl-cal-ring-wrap { position: relative; width: 124px; height: 124px; margin: 0 auto 12px; }
.sl-cal-ring-svg { transform: rotate(-90deg); width: 124px; height: 124px; }
.sl-cal-ring-bg { fill: none; stroke: rgba(148, 163, 184, 0.2); stroke-width: 7; }
.sl-cal-ring-fg {
  fill: none; stroke: #3b82f6; stroke-width: 7; stroke-linecap: round;
  transition: stroke-dashoffset 0.12s linear, stroke 0.2s ease;
}
.sl-cal-ring-center {
  position: absolute; inset: 0; display: flex; flex-direction: column;
  align-items: center; justify-content: center;
}
.sl-cal-timer { font-size: 24px; font-weight: 700; font-variant-numeric: tabular-nums; }
.sl-cal-samples { font-size: 11px; color: #94a3b8; margin-top: 2px; }
.sl-cal-hint {
  min-height: 22px; margin: 6px 0 14px; padding: 5px 10px; border-radius: 8px;
  font-size: 12.5px; font-weight: 600; background: rgba(30, 58, 138, 0.45); color: #bfdbfe;
}
.sl-cal-hint.sl-hint-warn { background: rgba(120, 53, 15, 0.55); color: #fde68a; }
.sl-cal-hint.sl-hint-ok { background: rgba(20, 83, 45, 0.6); color: #bbf7d0; }
.sl-cal-actions { display: flex; justify-content: center; gap: 10px; }
.sl-cal-btn {
  padding: 7px 15px; border-radius: 8px; border: none; cursor: pointer;
  font-size: 12.5px; font-weight: 600; transition: filter 0.15s ease;
}
.sl-cal-btn:hover { filter: brightness(1.08); }
.sl-cal-btn-primary { background: #2563eb; color: #ffffff; }
.sl-cal-btn-ghost { background: rgba(148, 163, 184, 0.18); color: #e2e8f0; }
`;

  /**
   * 纯函数：把后端 FaceMetrics 映射为前端 HUD 状态灯展示文案与色调（便于无 DOM 单测）。
   */
  function deriveHudState(face) {
    if (!face) {
      return {
        gaze: { tone: "muted", text: "视线：等待视频流…" },
        expression: { tone: "muted", text: "表情：--" },
        calibrated: false,
      };
    }
    if (!face.face_detected) {
      return {
        gaze: { tone: "warn", text: "未检出人脸（请入镜）" },
        expression: { tone: "muted", text: "表情：缺测" },
        calibrated: Boolean(face.calibrated),
      };
    }
    if (face.occluded) {
      return {
        gaze: { tone: "warn", text: "面部遮挡或靠边" },
        expression: { tone: "muted", text: "表情：受遮挡" },
        calibrated: Boolean(face.calibrated),
      };
    }

    const contactPct =
      typeof face.eye_contact_score === "number"
        ? Math.round(Math.max(0, Math.min(1, face.eye_contact_score)) * 100)
        : null;

    let gaze;
    if (face.looking_down) {
      gaze = { tone: "danger", text: "告警：低头念稿" };
    } else if (face.gaze_away) {
      gaze = { tone: "warn", text: "提示：视线飘忽" };
    } else {
      const suffix = contactPct !== null ? ` ${contactPct}%` : "";
      gaze = { tone: "good", text: `视线聚焦${suffix}` };
    }

    const smile = typeof face.smile_score === "number" ? face.smile_score : 0;
    const frown = typeof face.frown_tension_score === "number" ? face.frown_tension_score : 0;
    let expression;
    if (frown >= 0.45 && frown > smile) {
      expression = { tone: "warn", text: "表情：略显紧绷" };
    } else if (smile >= 0.32) {
      expression = { tone: "good", text: "表情：微笑亲和" };
    } else {
      expression = { tone: "info", text: "表情：自然平稳" };
    }

    return {
      gaze,
      expression,
      calibrated: Boolean(face.calibrated),
    };
  }

  /**
   * 纯函数：归一化后端 CalibrationProgress 为引导弹层展示模型。
   */
  function deriveCalibrationView(cal, durationSec) {
    const total = typeof durationSec === "number" && durationSec > 0 ? durationSec : 3.0;
    if (!cal) {
      return {
        status: "idle",
        progress: 0,
        remainingText: `${total.toFixed(1)}s`,
        validSamples: 0,
        message: "点击开始校准，平视摄像头保持自然坐姿 3 秒",
        hintTone: "normal",
      };
    }
    const progress = Math.max(0, Math.min(1, Number(cal.progress || 0)));
    const remaining = typeof cal.remaining_sec === "number" ? Math.max(0, cal.remaining_sec) : total * (1 - progress);
    const warnHints = new Set(["no_face", "face_occluded", "hold_still", "insufficient_samples"]);
    let hintTone = "normal";
    if (cal.status === "completed" || cal.hint === "completed") {
      hintTone = "ok";
    } else if (cal.status === "failed" || warnHints.has(cal.hint)) {
      hintTone = "warn";
    }
    return {
      status: cal.status || "idle",
      progress,
      remainingText: cal.status === "completed" ? "完成" : `${remaining.toFixed(1)}s`,
      validSamples: Number(cal.valid_samples || 0),
      message: cal.message || "请平视摄像头，保持自然坐姿…",
      hintTone,
      baseline: cal.baseline || null,
    };
  }

  function injectStyles(doc) {
    if (!doc || doc.getElementById(STYLE_ID)) {
      return;
    }
    const style = doc.createElement("style");
    style.id = STYLE_ID;
    style.textContent = DEFAULT_STYLES;
    (doc.head || doc.documentElement).appendChild(style);
  }

  class CalibrationHUD {
    constructor(options = {}) {
      this.durationSec = options.durationSec || 3.0;
      this.autoHideDelayMs = typeof options.autoHideDelayMs === "number" ? options.autoHideDelayMs : 900;
      this.onRequestStart = typeof options.onRequestStart === "function" ? options.onRequestStart : null;
      this.onComplete = typeof options.onComplete === "function" ? options.onComplete : null;
      this.onSkip = typeof options.onSkip === "function" ? options.onSkip : null;
      this._completedNotified = false;
      this._hideTimer = null;
      this.container = null;

      if (options.container) {
        this.mount(options.container);
      }
    }

    mount(container) {
      const doc = container.ownerDocument || (typeof document !== "undefined" ? document : null);
      if (!doc) {
        throw new Error("CalibrationHUD.mount 需要有效的浏览器 DOM 容器");
      }
      injectStyles(doc);
      this.container = container;
      container.classList.add("sl-hud-host");

      this.rootBar = doc.createElement("div");
      this.rootBar.className = "sl-hud-bar";
      this.rootBar.innerHTML = `
        <div class="sl-hud-group">
          <div class="sl-hud-pill sl-tone-muted" data-role="gaze">
            <span class="sl-hud-dot"></span><span data-role="gaze-text">视线：等待视频流…</span>
          </div>
          <div class="sl-hud-pill sl-tone-muted" data-role="expr">
            <span class="sl-hud-dot"></span><span data-role="expr-text">表情：--</span>
          </div>
        </div>
        <button type="button" class="sl-hud-pill sl-hud-pill--btn sl-tone-muted" data-role="cal-badge">
          <span class="sl-hud-dot"></span><span data-role="cal-badge-text">未校准 · 点击3秒校准</span>
        </button>
      `;

      this.overlay = doc.createElement("div");
      this.overlay.className = "sl-cal-overlay sl-hidden";
      this.overlay.innerHTML = `
        <div class="sl-cal-card" role="dialog" aria-label="3秒个人基线校准">
          <h3 class="sl-cal-title">3 秒个人基线校准</h3>
          <p class="sl-cal-sub">消除不同身高、坐姿与摄像头角度带来的俯仰误报</p>
          <div class="sl-cal-ring-wrap">
            <svg class="sl-cal-ring-svg" viewBox="0 0 124 124">
              <circle class="sl-cal-ring-bg" cx="62" cy="62" r="${RING_RADIUS}"></circle>
              <circle class="sl-cal-ring-fg" data-role="ring-fg" cx="62" cy="62" r="${RING_RADIUS}"
                stroke-dasharray="${RING_CIRCUMFERENCE.toFixed(2)}"
                stroke-dashoffset="${RING_CIRCUMFERENCE.toFixed(2)}"></circle>
            </svg>
            <div class="sl-cal-ring-center">
              <span class="sl-cal-timer" data-role="timer">${this.durationSec.toFixed(1)}s</span>
              <span class="sl-cal-samples" data-role="samples">采样 0 帧</span>
            </div>
          </div>
          <div class="sl-cal-hint" data-role="hint">点击开始校准，平视摄像头保持自然坐姿 3 秒</div>
          <div class="sl-cal-actions">
            <button type="button" class="sl-cal-btn sl-cal-btn-primary" data-role="start-btn">开始 3 秒校准</button>
            <button type="button" class="sl-cal-btn sl-cal-btn-ghost" data-role="skip-btn">暂不校准</button>
          </div>
        </div>
      `;

      container.appendChild(this.rootBar);
      container.appendChild(this.overlay);

      this._els = {
        gazePill: this.rootBar.querySelector('[data-role="gaze"]'),
        gazeText: this.rootBar.querySelector('[data-role="gaze-text"]'),
        exprPill: this.rootBar.querySelector('[data-role="expr"]'),
        exprText: this.rootBar.querySelector('[data-role="expr-text"]'),
        calBadge: this.rootBar.querySelector('[data-role="cal-badge"]'),
        calBadgeText: this.rootBar.querySelector('[data-role="cal-badge-text"]'),
        ringFg: this.overlay.querySelector('[data-role="ring-fg"]'),
        timer: this.overlay.querySelector('[data-role="timer"]'),
        samples: this.overlay.querySelector('[data-role="samples"]'),
        hint: this.overlay.querySelector('[data-role="hint"]'),
        startBtn: this.overlay.querySelector('[data-role="start-btn"]'),
        skipBtn: this.overlay.querySelector('[data-role="skip-btn"]'),
      };

      this._els.calBadge.addEventListener("click", () => this.openCalibrationModal());
      this._els.startBtn.addEventListener("click", () => {
        this._completedNotified = false;
        if (this.onRequestStart) {
          this.onRequestStart();
        }
      });
      this._els.skipBtn.addEventListener("click", () => {
        this.closeCalibrationModal();
        if (this.onSkip) {
          this.onSkip();
        }
      });
      return this;
    }

    openCalibrationModal() {
      if (!this.overlay) return;
      if (this._hideTimer) {
        clearTimeout(this._hideTimer);
        this._hideTimer = null;
      }
      this.overlay.classList.remove("sl-hidden");
    }

    closeCalibrationModal() {
      if (!this.overlay) return;
      this.overlay.classList.add("sl-hidden");
    }

    _applyPillTone(el, tone) {
      el.classList.remove("sl-tone-good", "sl-tone-info", "sl-tone-warn", "sl-tone-danger", "sl-tone-muted");
      el.classList.add(`sl-tone-${tone}`);
    }

    updateMetrics(facePayload) {
      const state = deriveHudState(facePayload);
      if (!this._els) return state;

      this._applyPillTone(this._els.gazePill, state.gaze.tone);
      this._els.gazeText.textContent = state.gaze.text;

      this._applyPillTone(this._els.exprPill, state.expression.tone);
      this._els.exprText.textContent = state.expression.text;

      this._applyPillTone(this._els.calBadge, state.calibrated ? "good" : "muted");
      this._els.calBadgeText.textContent = state.calibrated ? "已个人校准 · 重新校准" : "未校准 · 点击3秒校准";
      return state;
    }

    updateCalibration(calibrationPayload) {
      const view = deriveCalibrationView(calibrationPayload, this.durationSec);
      if (!this._els) return view;

      if (view.status === "collecting") {
        this.openCalibrationModal();
      }
      const offset = RING_CIRCUMFERENCE * (1 - view.progress);
      this._els.ringFg.style.strokeDashoffset = offset.toFixed(2);
      this._els.ringFg.style.stroke =
        view.hintTone === "ok" ? "#22c55e" : view.hintTone === "warn" ? "#f59e0b" : "#3b82f6";

      this._els.timer.textContent = view.remainingText;
      this._els.samples.textContent = `有效采样 ${view.validSamples} 帧`;
      this._els.hint.textContent = view.message;
      this._els.hint.className =
        "sl-cal-hint" +
        (view.hintTone === "warn" ? " sl-hint-warn" : view.hintTone === "ok" ? " sl-hint-ok" : "");

      this._els.startBtn.textContent =
        view.status === "collecting" ? "校准采集中…" : view.status === "failed" ? "重新尝试校准" : "开始 3 秒校准";
      this._els.startBtn.disabled = view.status === "collecting";

      if (view.status === "completed" && !this._completedNotified) {
        this._completedNotified = true;
        if (this.onComplete) {
          this.onComplete(view.baseline);
        }
        if (this.autoHideDelayMs >= 0) {
          this._hideTimer = setTimeout(() => this.closeCalibrationModal(), this.autoHideDelayMs);
        }
      }
      return view;
    }

    /**
     * 统一消费成员 3 `/ws/session/{id}` 推送的 10Hz 消息（如 { face, calibration }）。
     */
    handleSocketMessage(message) {
      if (!message || typeof message !== "object") return;
      if ("face" in message) {
        this.updateMetrics(message.face);
      }
      if ("calibration" in message && message.calibration) {
        this.updateCalibration(message.calibration);
      }
    }

    destroy() {
      if (this._hideTimer) {
        clearTimeout(this._hideTimer);
      }
      if (this.rootBar && this.rootBar.parentNode) {
        this.rootBar.parentNode.removeChild(this.rootBar);
      }
      if (this.overlay && this.overlay.parentNode) {
        this.overlay.parentNode.removeChild(this.overlay);
      }
      this.container = null;
      this._els = null;
    }
  }

  return {
    CalibrationHUD,
    deriveHudState,
    deriveCalibrationView,
  };
});
