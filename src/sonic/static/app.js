// Sonic — minimal client-side JS

(function () {
    "use strict";

    // Only one audio element should play at a time
    document.addEventListener("play", function (e) {
        if (e.target.tagName !== "AUDIO") return;
        document.querySelectorAll("audio").forEach(function (a) {
            if (a !== e.target) a.pause();
        });
    }, true);

    // Dismiss autocomplete when clicking outside
    document.addEventListener("click", function (e) {
        var ac = document.getElementById("autocomplete");
        var input = document.querySelector(".search-input");
        if (ac && !ac.contains(e.target) && e.target !== input) {
            ac.innerHTML = "";
        }
    });

    // Loading states: progress bar + dim results
    document.addEventListener("htmx:beforeRequest", function (e) {
        document.querySelectorAll("audio").forEach(function (a) { a.pause(); });

        if (e.detail.target && e.detail.target.id === "results") {
            document.getElementById("progress-bar").classList.add("active");
            document.getElementById("results").classList.add("loading");
        }
    });

    document.addEventListener("htmx:afterSwap", function (e) {
        document.getElementById("progress-bar").classList.remove("active");
        var results = document.getElementById("results");
        if (results) results.classList.remove("loading");
    });

    document.addEventListener("htmx:responseError", function () {
        document.getElementById("progress-bar").classList.remove("active");
        var results = document.getElementById("results");
        if (results) results.classList.remove("loading");
    });
})();
