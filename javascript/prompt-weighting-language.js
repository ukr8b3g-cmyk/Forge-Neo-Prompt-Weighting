// Help is displayed for the actual controls and does not use Gradio's job inputs.
(() => {
    const key = "forge-neo-prompt-weighting-language";
    const controls = {
        "neo-pw-live": "live",
        "neo-pw-guide": "live",
        "neo-pw-automatic": "automatic",
        "neo-pw-method": "method",
        "neo-pw-strength": "strength",
        "neo-pw-check-terms": "preview",
        "neo-pw-positive-terms": "preview",
        "neo-pw-negative-terms": "preview",
        "neo-pw-startup-button": "startup",
    };
    const selector = Object.keys(controls).map(id => "#" + id).join(",");
    const mounted = new WeakSet();

    function mount() {
        const section = gradioApp().querySelector(".neo-pw-section");
        if (!section || mounted.has(section)) return;
        const language = section.querySelector("#neo-pw-language");
        if (!language?.querySelector('input[type="radio"]')) return;
        mounted.add(section);
        const tooltip = document.createElement("div");
        tooltip.id = "neo-pw-floating-help";
        tooltip.className = "neo-pw-tooltip";
        tooltip.setAttribute("role", "tooltip");
        tooltip.hidden = true;
        section.append(tooltip);

        let control, trigger, closeTimer, showTimer = null;
        const selected = () => language.querySelector(":checked")?.value === "English" ? "en" : "ja";
        function hide() {
            clearTimeout(closeTimer);
            clearTimeout(showTimer);
            showTimer = null;
            if (trigger?.getAttribute("aria-describedby") === tooltip.id) {
                trigger.removeAttribute("aria-describedby");
            }
            trigger = control = null;
            tooltip.hidden = true;
        }
        function show(element, origin) {
            hide();
            const languageCode = selected();
            const copy = section.querySelector("#neo-pw-tip-" + controls[element.id] + " > [lang=" + languageCode + "]");
            if (!copy) return;
            control = element;
            trigger = origin;
            tooltip.replaceChildren(copy.cloneNode(true));
            if (!trigger.hasAttribute("aria-describedby")) trigger.setAttribute("aria-describedby", tooltip.id);
            tooltip.hidden = false;
            const anchor = element.getBoundingClientRect();
            const box = tooltip.getBoundingClientRect();
            const x = Math.max(8, Math.min(anchor.left, innerWidth - box.width - 8));
            const y = anchor.bottom + box.height + 8 <= innerHeight
                ? anchor.bottom : Math.max(8, anchor.top - box.height);
            tooltip.style.left = x + "px";
            tooltip.style.top = y + "px";
        }
        function syncLanguage(event) {
            const code = event.target.value === "English" ? "en" : "ja";
            section.dataset.pwLanguage = code;
            hide();
            try { localStorage.setItem(key, code); } catch { /* optional storage */ }
        }
        section.dataset.pwLanguage = selected();
        language.addEventListener("change", syncLanguage);
        try {
            if (localStorage.getItem(key) === "en" && selected() !== "en") {
                // Let Gradio finish mounting the accordion's visible inputs
                // before sending the saved selection through its change event.
                const restore = new IntersectionObserver(([entry]) => {
                    if (!entry.isIntersecting) return;
                    restore.disconnect();
                    const input = [...language.querySelectorAll('input[type="radio"]')]
                        .find(radio => radio.value === "English");
                    if (input && !input.checked) input.click();
                });
                restore.observe(language);
            }
        } catch { /* Japanese is the default */ }

        function showOnHover(event) {
            if (event.target.closest(".neo-pw-tooltip")) {
                clearTimeout(closeTimer);
                return;
            }
            const next = event.target.closest(selector);
            if (!next || next === control || showTimer !== null) return;
            showTimer = setTimeout(() => show(next, next), 350);
        }
        section.addEventListener("pointerover", showOnHover);
        section.addEventListener("pointermove", showOnHover);
        section.addEventListener("pointerout", event => {
            const from = event.target.closest(selector);
            if (from && !from.contains(event.relatedTarget)) {
                clearTimeout(showTimer);
                showTimer = null;
            }
            if ((from === control && from && !from.contains(event.relatedTarget))
                || (event.target.closest(".neo-pw-tooltip") && !tooltip.contains(event.relatedTarget))) {
                closeTimer = setTimeout(hide, 120);
            }
        });
        section.addEventListener("focusin", event => {
            const next = event.target.closest(selector);
            if (next && event.target.matches(":focus-visible")) show(next, event.target);
        });
        section.addEventListener("focusout", event => {
            if (trigger === event.target) hide();
        });
        section.addEventListener("pointerdown", event => {
            if (!tooltip.contains(event.target)) hide();
        });
        section.addEventListener("keydown", event => {
            if (event.key === "Escape" && !tooltip.hidden) hide();
        });
        window.addEventListener("resize", hide);
        window.addEventListener("scroll", event => {
            if (!tooltip.contains(event.target)) hide();
        }, true);
    }
    onUiLoaded(mount);
    onUiUpdate(mount);
})();
