/*
 * Chat: Enter sends, the message box grows, Send turns into Stop while a
 * reply is written, files dropped on the page are attached, the reply
 * being written stays in view. The answers' charts, code and boxes are
 * components/results.js's.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var root = TextLab.root;

  /*
   * The page [data-chat] holds the conversation (#chat-thread: a message
   * and its reply's card per .exchange), the message box (form
   * [data-chat-composer]) and the side panel (#chat-panel-body, refreshed
   * from data-chat-panel-url after each reply). A reply's card carries
   * data-job-active while it waits or is written.
   *
   * The page follows the reply being written: while the reader is at the
   * foot of the conversation, every change of its size (a word, the
   * thinking, a chart drawn) scrolls to the foot again (a ResizeObserver,
   * so it does not depend on what changed it). Scrolling up stops that;
   * scrolling back to the foot, or sending a message, starts it again.
   * Once no reply is written (and its charts are drawn), the page stays
   * put, so a box the reader opens does not move it.
   */
  var chatFollow = true;
  var chatLastY = window.scrollY;
  var followUntil = 0;
  var touchY = null;

  // Milliseconds the page still follows a reply after it ended: its
  // charts are drawn then.
  var FOLLOW_AFTER = 4000;

  function chatPage() {
    return document.querySelector("[data-chat]");
  }

  function chatActive() {
    return document.querySelector("#chat-thread [data-chat-answer][data-job-active]");
  }

  function atFoot(slack) {
    var page = document.documentElement;
    return window.innerHeight + window.scrollY >= page.scrollHeight - slack;
  }

  function toFoot() {
    window.scrollTo(0, document.documentElement.scrollHeight);
    chatLastY = window.scrollY;
  }

  function follow() {
    chatFollow = true;
    toFoot();
  }

  // The reader scrolled the page up (scrolling the side panel does not
  // count).
  function stopFollowing(event) {
    var inPanel = event && event.target instanceof Element && event.target.closest(".chat__panel");
    if (chatPage() && !inPanel) {
      chatFollow = false;
    }
  }

  function growInput(area) {
    area.style.height = "auto";
    area.style.height = Math.min(area.scrollHeight, window.innerHeight * 0.4) + "px";
  }

  function syncComposer() {
    var form = document.querySelector("[data-chat-composer]");
    if (!form) {
      return;
    }
    var busy = chatActive() !== null;
    form.classList.toggle("is-busy", busy);
    form.querySelector("[data-chat-send]").hidden = busy;
    form.querySelector("[data-chat-stop]").hidden = !busy;
  }

  function chatBeforeUpdate() {
    if (!chatPage()) {
      return null;
    }
    var active = Array.prototype.map.call(
      document.querySelectorAll("#chat-thread [data-chat-answer][data-job-active]"),
      function (card) {
        return card.id;
      }
    );
    return { active: active };
  }

  function chatAfterUpdate(before) {
    if (!before) {
      return;
    }
    TextLab.keepOpen(document);
    syncComposer();
    if (chatFollow) {
      toFoot();
    }
    var ended = before.active.some(function (id) {
      var card = document.getElementById(id);
      return card && !card.hasAttribute("data-job-active");
    });
    if (ended) {
      followUntil = Date.now() + FOLLOW_AFTER;
    }
    var page = chatPage();
    if (ended && page && window.htmx) {
      window.htmx.ajax("GET", page.getAttribute("data-chat-panel-url"), {
        target: "#chat-panel-body",
        swap: "outerHTML"
      });
    }
  }

  /* The reader scrolls up: the page stops following the reply. */
  window.addEventListener(
    "wheel",
    function (event) {
      if (event.deltaY < 0) {
        stopFollowing(event);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchstart",
    function (event) {
      touchY = event.touches.length ? event.touches[0].clientY : null;
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    function (event) {
      if (touchY !== null && event.touches.length && event.touches[0].clientY > touchY + 4) {
        stopFollowing(event);
      }
    },
    { passive: true }
  );
  document.addEventListener("keydown", function (event) {
    var field = event.target instanceof Element && event.target.closest("input, textarea, select");
    if (!field && (event.key === "PageUp" || event.key === "ArrowUp" || event.key === "Home")) {
      stopFollowing(event);
    }
  });
  window.addEventListener(
    "scroll",
    function () {
      if (!chatPage()) {
        return;
      }
      var y = window.scrollY;
      if (atFoot(32)) {
        chatFollow = true;
      } else if (y < chatLastY - 1) {
        // The scroll bar dragged up: the page itself only scrolls down.
        chatFollow = false;
      }
      chatLastY = y;
    },
    { passive: true }
  );

  document.addEventListener("keydown", function (event) {
    var area = event.target instanceof Element ? event.target.closest("[data-chat-input]") : null;
    if (!area || event.key !== "Enter" || event.shiftKey || event.isComposing) {
      return;
    }
    event.preventDefault();
    var form = area.closest("form");
    if (area.value.trim() && !form.classList.contains("is-busy")) {
      form.requestSubmit();
    }
  });

  document.addEventListener("input", function (event) {
    if (event.target instanceof Element && event.target.matches("[data-chat-input]")) {
      growInput(event.target);
    }
  });

  document.addEventListener("htmx:afterRequest", function (event) {
    var element = event.detail.elt;
    if (!(element instanceof Element)) {
      return;
    }
    if (element.matches("[data-chat-attach]")) {
      // The same file can be chosen again after it was removed.
      element.querySelector("input[type='file']").value = "";
    } else if (element.matches("[data-chat-composer]") && event.detail.successful) {
      var area = element.querySelector("[data-chat-input]");
      area.value = "";
      growInput(area);
      syncComposer();
      follow();
    } else if (element.matches(".answer__again") && event.detail.successful) {
      follow();
    }
  });

  document.addEventListener("click", function (event) {
    var target = event.target instanceof Element ? event.target : null;
    if (!target) {
      return;
    }
    if (target.closest("[data-chat-stop]")) {
      var card = chatActive();
      if (card && window.htmx) {
        window.htmx.ajax("POST", root + "/jobs/" + card.id.replace(/^job-/, "") + "/cancel", {
          target: card,
          swap: "outerHTML"
        });
      }
      return;
    }
    var toggle = target.closest("[data-chat-panel-toggle]");
    if (toggle) {
      var page = chatPage();
      var open = !page.classList.contains("is-panel-open");
      page.classList.toggle("is-panel-open", open);
      toggle.setAttribute("aria-expanded", String(open));
    }
  });

  /* Files dropped anywhere on the page are attached (and never opened
     by the browser in place of the page). */
  function draggingFiles(event) {
    return event.dataTransfer && Array.prototype.indexOf.call(event.dataTransfer.types, "Files") >= 0;
  }

  ["dragenter", "dragover"].forEach(function (type) {
    document.addEventListener(type, function (event) {
      var page = chatPage();
      if (page && draggingFiles(event)) {
        event.preventDefault();
        page.classList.add("is-dragover");
      }
    });
  });
  document.addEventListener("dragleave", function (event) {
    var page = chatPage();
    if (page && !(event.relatedTarget instanceof Node)) {
      page.classList.remove("is-dragover");
    }
  });
  document.addEventListener("drop", function (event) {
    var page = chatPage();
    if (!page || !draggingFiles(event)) {
      return;
    }
    event.preventDefault();
    page.classList.remove("is-dragover");
    if (event.dataTransfer.files.length) {
      var input = page.querySelector("[data-chat-file]");
      input.files = event.dataTransfer.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
  });

  // Whatever changes the size of the conversation while a reply is
  // written, or of the message box while the reader types at the foot,
  // the foot stays in view.
  function watchChat() {
    var thread = document.getElementById("chat-thread");
    var composer = document.querySelector("[data-chat-composer]");
    if (!thread || !composer || !window.ResizeObserver) {
      return;
    }
    new ResizeObserver(function () {
      if (chatFollow && (chatActive() || Date.now() < followUntil)) {
        toFoot();
      }
    }).observe(thread);
    new ResizeObserver(function () {
      if (chatFollow) {
        toFoot();
      }
    }).observe(composer);
  }

  /* An update of the job stream: the reply's card may have changed. */
  var beforeUpdate = null;
  document.addEventListener("textlab:beforeupdate", function () {
    beforeUpdate = chatBeforeUpdate();
  });
  document.addEventListener("textlab:update", function () {
    chatAfterUpdate(beforeUpdate);
    beforeUpdate = null;
  });
  document.addEventListener("htmx:afterSettle", syncComposer);

  TextLab.onStart(function () {
    if (chatPage()) {
      syncComposer();
      watchChat();
      follow();
    }
  });
})();
