(function () {
  const tocPath = "vbcfg.json";
  const pageBase = "pages/";

  const state = {
    book: null,
    currentPage: null,
    currentMarkdown: "",
  };

  const navEl = document.getElementById("nav");
  const contentEl = document.getElementById("content");
  const brandTitleEl = document.getElementById("brand-title");
  const brandSubtitleEl = document.getElementById("brand-subtitle");
  const analysisToggleEl = document.getElementById("analysis-toggle");
  const analysisPanelEl = document.getElementById("analysis-panel");
  const analysisStatusEl = document.getElementById("analysis-status");
  const analysisAnswerEl = document.getElementById("analysis-answer");
  const customQuestionEl = document.getElementById("custom-question");

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  function renderMarkdown(markdown) {
    if (window.marked) {
      return window.marked.parse(markdown, { mangle: false, headerIds: false });
    }
    return "<pre>" + escapeHtml(markdown) + "</pre>";
  }

  function setAnalysisOpen(isOpen) {
    analysisPanelEl.hidden = !isOpen;
    analysisToggleEl.setAttribute("aria-expanded", String(isOpen));
    analysisToggleEl.textContent = isOpen ? "Hide deeper analysis" : "Run deeper analysis";
  }

  function resetAnalysis(question) {
    analysisAnswerEl.hidden = true;
    analysisAnswerEl.innerHTML = "";
    analysisStatusEl.classList.remove("error");
    analysisStatusEl.textContent = question
      ? "Running deeper analysis..."
      : "Choose a prompt above or press Enter after typing your own question.";

    document.querySelectorAll(".analysis-option.active").forEach((node) => {
      node.classList.remove("active");
    });
  }

  async function loadJson() {
    const response = await fetch(tocPath);
    if (!response.ok) {
      throw new Error("Unable to load vbcfg.json");
    }
    return response.json();
  }

  async function loadPage(page, button, clusterTitle) {
    document.querySelectorAll(".question.active").forEach((node) => node.classList.remove("active"));
    if (button) {
      button.classList.add("active");
    }

    contentEl.className = "status";
    contentEl.textContent = "Loading page...";
    resetAnalysis("");
    customQuestionEl.value = "";

    const url = new URL(page.url, new URL(pageBase, window.location.href));
    const response = await fetch(url.href);
    if (!response.ok) {
      contentEl.textContent = "Failed to load the selected page.";
      return;
    }

    const markdown = await response.text();
    state.currentPage = {
      title: page.title,
      clusterTitle: clusterTitle,
    };
    state.currentMarkdown = markdown;

    contentEl.className = "rendered";
    contentEl.innerHTML = renderMarkdown(markdown);
  }

  async function runAnalysis(question, sourceButton) {
    if (!state.currentMarkdown || !state.currentPage) {
      analysisStatusEl.classList.add("error");
      analysisStatusEl.textContent = "Select a report section before running deeper analysis.";
      return;
    }

    setAnalysisOpen(true);
    resetAnalysis(question);
    if (sourceButton) {
      sourceButton.classList.add("active");
    }

    const payload = {
      question: question,
      context: state.currentMarkdown,
      report_title: state.book ? state.book.title : "",
      cluster_title: state.currentPage.clusterTitle,
      page_title: state.currentPage.title,
    };

    try {
      const response = await fetch("api/deeper-analysis", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.error || "The deeper analysis request failed.");
      }

      analysisStatusEl.classList.remove("error");
      analysisStatusEl.textContent = data.model
        ? "Analysis generated with " + data.model + "."
        : "Analysis complete.";
      analysisAnswerEl.innerHTML = renderMarkdown(data.answer || "");
      analysisAnswerEl.hidden = false;
    } catch (error) {
      analysisAnswerEl.hidden = true;
      analysisAnswerEl.innerHTML = "";
      analysisStatusEl.classList.add("error");
      analysisStatusEl.textContent = error.message.indexOf("Failed to fetch") >= 0
        ? "The analysis endpoint is unavailable. Serve this SmartBook with code/serve_smartbook.py to enable deeper analysis."
        : error.message;
    }
  }

  function buildNav(book) {
    navEl.innerHTML = "";
    state.book = book;

    brandTitleEl.textContent = "SmartBook";
    brandSubtitleEl.textContent = "Select a strategic question to load its summary, grounded claims, and deeper analysis options.";

    const dateLabel = document.createElement("p");
    dateLabel.className = "subtitle";
    dateLabel.style.marginBottom = "14px";
    dateLabel.textContent = book.title;
    navEl.appendChild(dateLabel);

    book.sections.forEach((cluster, clusterIndex) => {
      const clusterWrap = document.createElement("section");
      clusterWrap.className = "cluster";

      const title = document.createElement("h2");
      title.className = "cluster-title";
      title.textContent = cluster.title;
      clusterWrap.appendChild(title);

      const questionList = document.createElement("div");
      questionList.className = "question-list";

      cluster.sections.forEach((page, pageIndex) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "question";
        button.textContent = page.title;
        button.addEventListener("click", () => {
          loadPage(page, button, cluster.title).catch((error) => {
            contentEl.className = "status";
            contentEl.textContent = error.message;
          });
        });
        questionList.appendChild(button);

        if (clusterIndex === 0 && pageIndex === 0) {
          loadPage(page, button, cluster.title).catch((error) => {
            contentEl.className = "status";
            contentEl.textContent = error.message;
          });
        }
      });

      clusterWrap.appendChild(questionList);
      navEl.appendChild(clusterWrap);
    });
  }

  analysisToggleEl.addEventListener("click", () => {
    setAnalysisOpen(analysisPanelEl.hidden);
  });

  document.querySelectorAll(".analysis-option").forEach((button) => {
    button.addEventListener("click", () => {
      runAnalysis(button.dataset.question, button);
    });
  });

  customQuestionEl.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") {
      return;
    }
    event.preventDefault();
    const question = customQuestionEl.value.trim();
    if (!question) {
      return;
    }
    runAnalysis(question, null);
  });

  loadJson()
    .then((data) => {
      if (!data.data || !data.data.length) {
        throw new Error("SmartBook table of contents is empty.");
      }
      buildNav(data.data[0]);
    })
    .catch((error) => {
      navEl.textContent = error.message;
      contentEl.textContent = error.message;
    });
})();
