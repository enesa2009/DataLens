/* ==========================================================================
   DataLens frontend
   --------------------------------------------------------------------------
   1. Helpers
   2. Navigation
   3. Upload
   4. Showing the analysis (overview, insights, statistics)
   5. Interactive data table
   6. Charts
   7. Ask DataLens
   8. Start-up

   Safety note: dataset values come from user files, so they are always
   inserted with textContent (never innerHTML). This stops a CSV file from
   injecting HTML or scripts into the page.
   ========================================================================== */

"use strict";

/* 1. Helpers ------------------------------------------------------------- */

const PRIMARY = "#3157D5";
const PRIMARY_FILL = "rgba(49, 87, 213, 0.10)";
// Fixed order of colours for pie slices (checked for colour-blind separation).
const PIE_COLOURS = ["#3157D5", "#F47230", "#00B894", "#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647"];

// The analysis returned by the server for the current dataset.
let currentAnalysis = null;

function byId(id) {
    return document.getElementById(id);
}

/** Create an element with an optional class and text. */
function createElement(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = text;
    return element;
}

/** Format a number like the Python backend: 1,234 or 1,234.56, with an optional currency symbol. */
function formatNumber(value, currency) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    const isWhole = Number.isInteger(value);
    const text = Math.abs(value).toLocaleString("en-GB", {
        minimumFractionDigits: isWhole ? 0 : 2,
        maximumFractionDigits: isWhole ? 0 : 2,
    });
    return (value < 0 ? "-" : "") + (currency || "") + text;
}

/** Short numbers for chart axes: 12.5K, 1.2M. */
function formatCompact(value, currency) {
    const text = new Intl.NumberFormat("en-GB", { notation: "compact", maximumFractionDigits: 1 }).format(Math.abs(value));
    return (value < 0 ? "-" : "") + (currency || "") + text;
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + " bytes";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

/**
 * Send a request and return the JSON response.
 * If the server sends an error, throw an Error with its friendly message.
 */
async function requestJson(url, options) {
    let response;
    try {
        response = await fetch(url, options);
    } catch (networkError) {
        throw new Error("Could not reach the DataLens server. Check that it is running and try again.");
    }

    let data = null;
    try {
        data = await response.json();
    } catch (parseError) {
        data = null;
    }

    if (!response.ok) {
        if (response.status === 413) throw new Error("This file is too large to upload.");
        throw new Error((data && data.error) || "Something went wrong. Please try again.");
    }
    return data;
}

/** Show a short message at the bottom of the screen. */
let toastTimer = null;
function showToast(message) {
    const toast = byId("toast");
    toast.textContent = message;
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.hidden = true; }, 3200);
}

/** Fill a <tbody> or <thead> with rows of plain text cells. */
function fillRows(container, rows, cellTag) {
    container.replaceChildren();
    rows.forEach((row) => {
        const tr = document.createElement("tr");
        row.forEach((cell) => tr.appendChild(createElement(cellTag || "td", null, cell)));
        container.appendChild(tr);
    });
}

/** Wait until the user stops typing before running a function. */
function debounce(callback, delay) {
    let timer = null;
    return (...args) => {
        clearTimeout(timer);
        timer = setTimeout(() => callback(...args), delay);
    };
}

/* 2. Navigation ---------------------------------------------------------- */

function setupNavigation() {
    const toggle = byId("nav-toggle");
    const links = byId("nav-links");

    toggle.addEventListener("click", () => {
        const isOpen = links.classList.toggle("open");
        toggle.setAttribute("aria-expanded", String(isOpen));
    });

    // Close the mobile menu after choosing a link.
    links.querySelectorAll("a").forEach((link) => {
        link.addEventListener("click", () => {
            links.classList.remove("open");
            toggle.setAttribute("aria-expanded", "false");
        });
    });
}

/* 3. Upload -------------------------------------------------------------- */

let selectedFile = null;

function setupUpload() {
    const form = byId("upload-form");
    const input = byId("file-input");
    const dropzone = byId("dropzone");

    input.addEventListener("change", () => selectFile(input.files[0]));

    // Drag and drop
    ["dragenter", "dragover"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropzone.classList.add("dragging");
        });
    });
    ["dragleave", "drop"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropzone.classList.remove("dragging");
        });
    });
    dropzone.addEventListener("drop", (event) => {
        const file = event.dataTransfer.files[0];
        if (file) selectFile(file);
    });

    form.addEventListener("submit", (event) => {
        event.preventDefault();
        uploadSelectedFile();
    });

    document.querySelectorAll('[data-action="load-sample"]').forEach((button) => {
        button.addEventListener("click", loadSampleDataset);
    });

    byId("remove-dataset").addEventListener("click", removeDataset);
}

/** Check a chosen file in the browser before uploading it. */
function validateFile(file) {
    const maxMegabytes = Number(byId("upload-form").dataset.maxMb);
    if (!file) return "Please choose a CSV file to upload.";
    if (!file.name.toLowerCase().endsWith(".csv")) return "Only CSV files (.csv) are supported at the moment.";
    if (file.size === 0) return "The file is empty. Please choose a CSV file that contains data.";
    if (file.size > maxMegabytes * 1024 * 1024) return `This file is too large. The maximum size is ${maxMegabytes} MB.`;
    return null;
}

function selectFile(file) {
    const problem = validateFile(file);
    showUploadError(problem);

    selectedFile = problem ? null : file;
    byId("upload-button").disabled = !selectedFile;
    byId("selected-file").hidden = !file;
    if (file) {
        byId("selected-file-name").textContent = file.name;
        byId("selected-file-size").textContent = formatFileSize(file.size);
    }
}

function showUploadError(message) {
    const box = byId("upload-error");
    box.textContent = message || "";
    box.hidden = !message;
}

function setUploading(isUploading, message) {
    byId("upload-status").hidden = !isUploading;
    byId("upload-status-text").textContent = message || "Analysing your dataset…";
    byId("upload-button").disabled = isUploading || !selectedFile;
    document.querySelectorAll('[data-action="load-sample"]').forEach((button) => { button.disabled = isUploading; });
}

async function uploadSelectedFile() {
    const problem = validateFile(selectedFile);
    if (problem) {
        showUploadError(problem);
        return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);
    await runUpload(() => requestJson("/api/upload", { method: "POST", body: formData }), "Uploading and analysing your dataset…");
}

async function loadSampleDataset() {
    document.getElementById("upload").scrollIntoView();
    await runUpload(() => requestJson("/api/sample", { method: "POST" }), "Loading the sample sales dataset…");
}

/** Shared steps for uploading a file or loading the sample. */
async function runUpload(sendRequest, message) {
    showUploadError(null);
    setUploading(true, message);
    try {
        const analysis = await sendRequest();
        showResults(analysis);
        showToast(`${analysis.filename} analysed successfully.`);
    } catch (error) {
        showUploadError(error.message);
    } finally {
        setUploading(false);
    }
}

async function removeDataset() {
    try {
        await requestJson("/api/reset", { method: "POST" });
    } catch (error) {
        // Even if the request fails, clear the page so the user can start again.
    }
    currentAnalysis = null;
    byId("results").hidden = true;
    byId("upload-form").reset();
    selectFile(null);
    byId("selected-file").hidden = true;
    showUploadError(null);
    byId("upload").scrollIntoView();
    showToast("Dataset removed.");
}

/* 4. Showing the analysis ------------------------------------------------ */

function showResults(analysis) {
    currentAnalysis = analysis;
    const summary = analysis.summary;

    byId("dataset-name").textContent = analysis.filename;
    byId("dataset-dimensions").textContent =
        `${summary.rows.toLocaleString("en-GB")} rows × ${summary.columns.toLocaleString("en-GB")} columns`;

    renderWarnings(analysis.warnings);
    renderSummaryCards(summary);
    renderColumnInfo(analysis.columns);
    renderObservations(analysis.observations);
    renderQuality(analysis);
    renderNumericalStats(analysis);
    renderCategoricalStats(analysis);
    renderSuggestions(analysis.suggestions);
    byId("answer-area").replaceChildren();

    byId("results").hidden = false;
    setupTableForDataset();
    setupChartControls(analysis);

    byId("results").scrollIntoView();
}

function renderWarnings(warnings) {
    const container = byId("dataset-warnings");
    container.replaceChildren();
    warnings.forEach((message) => container.appendChild(createElement("div", "alert alert-warning", message)));
}

function renderSummaryCards(summary) {
    const cells = summary.rows * summary.columns;
    const missingShare = cells ? ((summary.missing / cells) * 100).toFixed(1) : 0;
    const extraTypes = [];
    if (summary.date) extraTypes.push(`${summary.date} date`);
    if (summary.identifier) extraTypes.push(`${summary.identifier} ID`);

    const cards = [
        { title: "Total rows", value: summary.rows, text: "Records in the dataset." },
        { title: "Total columns", value: summary.columns, text: "Fields describing each record." },
        {
            title: "Missing values", value: summary.missing, attention: summary.missing > 0,
            text: summary.missing ? `${missingShare}% of all cells are empty.` : "Every cell has a value.",
        },
        {
            title: "Duplicate rows", value: summary.duplicates, attention: summary.duplicates > 0,
            text: summary.duplicates ? "Rows identical to an earlier row." : "No repeated rows found.",
        },
        { title: "Numerical columns", value: summary.numerical, text: "Columns you can calculate with." },
        {
            title: "Categorical columns", value: summary.categorical,
            text: "Text labels such as names or groups" + (extraTypes.length ? `, plus ${extraTypes.join(" and ")} column(s).` : "."),
        },
    ];

    const grid = byId("summary-cards");
    grid.replaceChildren();
    cards.forEach((card) => {
        const element = createElement("article", "summary-card" + (card.attention ? " attention" : ""));
        element.appendChild(createElement("h4", null, card.title));
        element.appendChild(createElement("div", "summary-value", card.value.toLocaleString("en-GB")));
        element.appendChild(createElement("p", null, card.text));
        grid.appendChild(element);
    });
}

const TYPE_NAMES = { numerical: "Numerical", categorical: "Categorical", date: "Date", identifier: "ID" };

function renderColumnInfo(columns) {
    const body = byId("column-info");
    body.replaceChildren();
    columns.forEach((column) => {
        const row = document.createElement("tr");
        row.appendChild(createElement("td", null, column.name));

        const typeCell = document.createElement("td");
        typeCell.appendChild(createElement("span", `type-badge type-${column.type}`, TYPE_NAMES[column.type]));
        row.appendChild(typeCell);

        row.appendChild(createElement("td", null, column.missing.toLocaleString("en-GB")));
        row.appendChild(createElement("td", null, column.unique.toLocaleString("en-GB")));
        row.appendChild(createElement("td", "example-cell", column.example === null ? "—" : String(column.example)));
        body.appendChild(row);
    });
}

function renderObservations(observations) {
    const list = byId("observations");
    list.replaceChildren();
    observations.forEach((sentence) => list.appendChild(createElement("li", null, sentence)));
}

function renderQuality(analysis) {
    const { summary, quality } = analysis;
    const items = [];

    if (summary.missing === 0) {
        items.push(["good", "No missing values."]);
    } else {
        const columns = quality.missing_by_column.slice(0, 4).map((item) => `${item.column} (${item.missing})`).join(", ");
        items.push(["warn", `${summary.missing.toLocaleString("en-GB")} missing values, mostly in: ${columns}.`]);
    }

    items.push(summary.duplicates === 0
        ? ["good", "No duplicate rows."]
        : ["warn", `${summary.duplicates.toLocaleString("en-GB")} duplicate rows. These may be double-counted in totals.`]);

    quality.high_missing.forEach((column) => {
        items.push(["warn", `${column} is missing in more than 30% of rows, so results for it may be unreliable.`]);
    });

    if (quality.constant_columns.length === 0) {
        items.push(["good", "Every column has more than one distinct value."]);
    } else {
        quality.constant_columns.forEach((column) => {
            items.push(["warn", `${column} has the same value in every row, so it doesn't help tell records apart.`]);
        });
    }

    if (quality.outlier_columns.length === 0 && summary.numerical > 0) {
        items.push(["good", "No unusual values detected in the numerical columns."]);
    }
    quality.outlier_columns.forEach((item) => {
        items.push(["warn", `${item.column} has ${item.outliers} unusual value(s) far outside its typical range. Worth double-checking.`]);
    });

    const list = byId("quality");
    list.replaceChildren();
    items.forEach(([status, text]) => list.appendChild(createElement("li", status, text)));
}

function renderNumericalStats(analysis) {
    const columns = analysis.types.numerical;
    byId("numerical-card").hidden = columns.length === 0;

    const rows = columns
        .filter((column) => analysis.numerical[column])
        .map((column) => {
            const f = analysis.numerical[column].formatted;
            return [column, f.mean, f.median, f.min, f.max, f.sum, f.std, f.range, String(analysis.numerical[column].outliers)];
        });
    fillRows(byId("numerical-stats"), rows);
}

function renderCategoricalStats(analysis) {
    const grid = byId("categorical-stats");
    grid.replaceChildren();

    analysis.types.categorical.forEach((column) => {
        const stats = analysis.categorical[column];
        if (!stats) return;

        const card = createElement("article", "card category-card");
        const header = createElement("div", "card-header");
        header.appendChild(createElement("h4", null, column));
        header.appendChild(createElement("p", "muted", `${stats.unique.toLocaleString("en-GB")} different values`));
        card.appendChild(header);

        const facts = createElement("dl", "facts");
        const addFact = (label, value) => {
            facts.appendChild(createElement("dt", null, label));
            facts.appendChild(createElement("dd", null, value));
        };
        if (stats.all_unique) {
            addFact("Values", "Every value is unique");
        } else {
            addFact("Most common", `${stats.most_common} (${stats.most_common_count})`);
            addFact("Least common", `${stats.least_common} (${stats.least_common_count})`);
        }
        card.appendChild(facts);

        // Frequency bars for the top values
        const largest = stats.top_values.length ? stats.top_values[0].count : 1;
        stats.top_values.forEach((item) => {
            const row = createElement("div", "frequency-row");
            row.appendChild(createElement("span", "frequency-label", item.value));
            row.appendChild(createElement("span", "frequency-count", `${item.count.toLocaleString("en-GB")} · ${item.percent}`));
            const bar = createElement("div", "frequency-bar");
            const fill = document.createElement("span");
            fill.style.width = `${(item.count / largest) * 100}%`;
            bar.appendChild(fill);
            row.appendChild(bar);
            card.appendChild(row);
        });

        grid.appendChild(card);
    });
}

/* 5. Interactive data table --------------------------------------------- */

const tableState = { page: 1, pageSize: 25, search: "", sort: null, direction: "asc" };
let latestTableRequest = 0;

function setupTableControls() {
    byId("table-search").addEventListener("input", debounce((event) => {
        tableState.search = event.target.value;
        tableState.page = 1;
        loadTablePage();
    }, 250));

    byId("page-size").addEventListener("change", (event) => {
        tableState.pageSize = Number(event.target.value);
        tableState.page = 1;
        loadTablePage();
    });

    byId("prev-page").addEventListener("click", () => {
        tableState.page -= 1;
        loadTablePage();
    });
    byId("next-page").addEventListener("click", () => {
        tableState.page += 1;
        loadTablePage();
    });
}

function setupTableForDataset() {
    tableState.page = 1;
    tableState.search = "";
    tableState.sort = null;
    tableState.direction = "asc";
    byId("table-search").value = "";
    renderTableHeader(currentAnalysis.columns.map((column) => column.name));
    loadTablePage();
}

function renderTableHeader(columns) {
    const row = document.createElement("tr");
    row.appendChild(createElement("th", "row-number", "#"));

    columns.forEach((column) => {
        const th = document.createElement("th");
        th.dataset.column = column;
        if (isNumberColumn(column)) th.classList.add("number");

        const button = createElement("button", "sort-button");
        button.type = "button";
        button.appendChild(createElement("span", null, column));
        button.appendChild(createElement("span", "sort-icon", "↕"));
        button.addEventListener("click", () => changeSort(column));
        th.appendChild(button);
        row.appendChild(th);
    });

    byId("data-table-head").replaceChildren(row);
}

function changeSort(column) {
    if (tableState.sort === column) {
        tableState.direction = tableState.direction === "asc" ? "desc" : "asc";
    } else {
        tableState.sort = column;
        tableState.direction = "asc";
    }
    tableState.page = 1;

    // Update the arrows in the header
    byId("data-table-head").querySelectorAll("th[data-column]").forEach((th) => {
        const isSorted = th.dataset.column === tableState.sort;
        th.setAttribute("aria-sort", isSorted ? (tableState.direction === "asc" ? "ascending" : "descending") : "none");
        th.querySelector(".sort-icon").textContent = isSorted ? (tableState.direction === "asc" ? "▲" : "▼") : "↕";
    });
    loadTablePage();
}

function isNumberColumn(column) {
    return currentAnalysis && currentAnalysis.types.numerical.includes(column);
}

async function loadTablePage() {
    const params = new URLSearchParams({
        page: tableState.page,
        page_size: tableState.pageSize,
        search: tableState.search,
        direction: tableState.direction,
    });
    if (tableState.sort) params.set("sort", tableState.sort);

    // Ignore slow responses that arrive after a newer request.
    const requestNumber = ++latestTableRequest;
    try {
        const page = await requestJson("/api/rows?" + params.toString());
        if (requestNumber !== latestTableRequest) return;
        renderTablePage(page);
    } catch (error) {
        if (requestNumber !== latestTableRequest) return;
        byId("data-table-body").replaceChildren();
        byId("table-info").textContent = error.message;
    }
}

function renderTablePage(page) {
    tableState.page = page.page;
    const body = byId("data-table-body");
    body.replaceChildren();

    page.rows.forEach((values, index) => {
        const row = document.createElement("tr");
        row.appendChild(createElement("td", "row-number", String(page.first_row_number + index)));

        values.forEach((value, columnIndex) => {
            const column = page.columns[columnIndex];
            const cell = document.createElement("td");
            if (value === null) {
                cell.textContent = "—";
                cell.className = "empty-cell";
                cell.title = "Missing value";
            } else if (isNumberColumn(column) && typeof value === "number") {
                cell.textContent = formatNumber(value, currentAnalysis.currencies[column]);
                cell.className = "number";
            } else {
                cell.textContent = String(value);
                cell.title = String(value);
            }
            row.appendChild(cell);
        });
        body.appendChild(row);
    });

    // "Showing 1–25 of 243 rows"
    const info = byId("table-info");
    if (page.total_matches === 0) {
        info.textContent = `No rows match “${tableState.search}”.`;
    } else {
        const range = `${page.first_row_number.toLocaleString("en-GB")}–${page.last_row_number.toLocaleString("en-GB")}`;
        const matchText = tableState.search
            ? `${page.total_matches.toLocaleString("en-GB")} matching rows (${page.total_rows.toLocaleString("en-GB")} in total)`
            : `${page.total_rows.toLocaleString("en-GB")} rows`;
        info.textContent = `Showing ${range} of ${matchText}`;
    }

    byId("page-info").textContent = `Page ${page.page} of ${page.total_pages}`;
    byId("prev-page").disabled = page.page <= 1;
    byId("next-page").disabled = page.page >= page.total_pages;
}

/* 6. Charts -------------------------------------------------------------- */

let mainChart = null;
let chartType = "bar";

function chartsAvailable() {
    return typeof window.Chart !== "undefined";
}

function setupChartControlEvents() {
    ["chart-value", "chart-group", "chart-aggregation"].forEach((id) => {
        byId(id).addEventListener("change", () => {
            updateControlStates();
            loadChart();
        });
    });

    byId("chart-type").querySelectorAll("button").forEach((button) => {
        button.addEventListener("click", () => {
            chartType = button.dataset.type;
            byId("chart-type").querySelectorAll("button").forEach((other) => {
                other.classList.toggle("active", other === button);
                other.setAttribute("aria-pressed", String(other === button));
            });
            loadChart();
        });
    });

    if (chartsAvailable()) {
        Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
        Chart.defaults.color = "#5F6A80";
    }
}

function addOption(select, value, label) {
    const option = createElement("option", null, label);
    option.value = value;
    select.appendChild(option);
}

/** Fill the chart drop-downs with this dataset's columns and pick sensible defaults. */
function setupChartControls(analysis) {
    const types = analysis.types;
    const valueSelect = byId("chart-value");
    const groupSelect = byId("chart-group");
    valueSelect.replaceChildren();
    groupSelect.replaceChildren();

    if (types.numerical.length === 0) {
        addOption(valueSelect, "", "Records (no numerical columns)");
        byId("chart-aggregation").value = "count";
    } else {
        types.numerical.forEach((column) => addOption(valueSelect, column, column));
        byId("chart-aggregation").value = "sum";
        // Prefer a money-like column, checking words in the same order as the backend.
        const preferredWords = ["revenue", "sales", "income", "profit", "amount", "total", "price"];
        for (const word of preferredWords) {
            const match = types.numerical.find((column) => column.toLowerCase().includes(word));
            if (match) {
                valueSelect.value = match;
                break;
            }
        }
    }

    addOption(groupSelect, "", "Nothing (individual records)");
    types.categorical.forEach((column) => addOption(groupSelect, column, column));
    types.date.forEach((column) => addOption(groupSelect, column, `${column} (over time)`));

    // Default grouping: a category column with a manageable number of values.
    const goodCategory = analysis.columns.find((column) => column.type === "categorical" && column.unique >= 2 && column.unique <= 30);
    if (goodCategory) groupSelect.value = goodCategory.name;
    else if (types.date.length) groupSelect.value = types.date[0];

    updateControlStates();
    loadChart();
}

/** Disable options that do not apply to the current choices. */
function updateControlStates() {
    const hasGroup = byId("chart-group").value !== "";
    const aggregation = byId("chart-aggregation");
    const noNumbers = currentAnalysis.types.numerical.length === 0;

    aggregation.disabled = !hasGroup || noNumbers;
    if (noNumbers) aggregation.value = "count";
    byId("chart-value").disabled = noNumbers || (hasGroup && aggregation.value === "count");
}

function showChartMessage(message) {
    const box = byId("chart-message");
    box.textContent = message || "";
    box.hidden = !message;
}

async function loadChart() {
    if (!chartsAvailable()) {
        showChartMessage("The chart library could not be loaded. Check your internet connection and refresh the page.");
        return;
    }

    const params = new URLSearchParams({
        value: byId("chart-value").value,
        group: byId("chart-group").value,
        aggregation: byId("chart-aggregation").value,
        chart_type: chartType,
    });

    try {
        const chart = await requestJson("/api/chart?" + params.toString());
        showChartMessage(null);
        drawMainChart(chart);
        renderChartSummary(chart);
    } catch (error) {
        if (mainChart) mainChart.destroy();
        mainChart = null;
        byId("chart-title").textContent = "";
        byId("chart-note").textContent = "";
        byId("chart-summary").hidden = true;
        showChartMessage(error.message);
    }
}

/** Build the Chart.js settings. Shared by the main chart and answer charts. */
function buildChartConfig(type, labels, values, options) {
    const isPie = type === "pie";
    const isLine = type === "line";
    const currency = options.currency || null;
    const total = values.reduce((sum, value) => sum + value, 0);

    const dataset = {
        label: options.label || "",
        data: values,
        backgroundColor: isPie ? PIE_COLOURS.slice(0, values.length) : (isLine ? PRIMARY_FILL : PRIMARY),
        borderColor: isPie ? "#FFFFFF" : PRIMARY,
        borderWidth: isPie ? 2 : (isLine ? 2 : 0),
        borderRadius: type === "bar" ? 4 : 0,
        maxBarThickness: 56,
        fill: isLine,
        tension: 0, // straight lines: curves could suggest values that don't exist
        pointRadius: isLine && values.length > 60 ? 0 : 3,
        pointHoverRadius: 5,
        pointBackgroundColor: PRIMARY,
    };

    const tooltipLabel = (context) => {
        const value = isPie ? context.parsed : context.parsed.y;
        let text = formatNumber(value, currency);
        if (isPie && total > 0) text += ` (${((value / total) * 100).toFixed(1)}%)`;
        return `${options.label ? options.label + ": " : ""}${text}`;
    };

    const config = {
        type: type,
        data: { labels: labels, datasets: [dataset] },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 250 },
            interaction: { mode: isPie ? "nearest" : "index", intersect: isPie },
            plugins: {
                legend: { display: isPie, position: "right", labels: { boxWidth: 12, boxHeight: 12, padding: 14 } },
                tooltip: { callbacks: { label: tooltipLabel }, padding: 10, backgroundColor: "#172033" },
            },
        },
    };

    if (!isPie) {
        config.options.scales = {
            x: {
                grid: { display: false },
                title: { display: Boolean(options.xLabel), text: options.xLabel },
                ticks: { maxRotation: 45, autoSkip: true, maxTicksLimit: 16 },
            },
            y: {
                beginAtZero: type === "bar" || values.every((value) => value >= 0),
                grid: { color: "#EEF1F6" },
                border: { display: false },
                title: { display: Boolean(options.yLabel), text: options.yLabel },
                ticks: { callback: (value) => formatCompact(value, currency) },
            },
        };
    }
    return config;
}

function drawMainChart(chart) {
    if (mainChart) mainChart.destroy();
    byId("chart-title").textContent = chart.title;
    byId("chart-note").textContent = chart.note || "";

    const config = buildChartConfig(chart.chart_type, chart.labels, chart.values, {
        label: chart.y_label,
        currency: chart.currency,
        xLabel: chart.x_label,
        yLabel: chart.y_label,
    });
    // On small screens put the pie legend underneath.
    if (chart.chart_type === "pie" && window.innerWidth < 600) {
        config.options.plugins.legend.position = "bottom";
    }
    mainChart = new Chart(byId("main-chart"), config);
    byId("main-chart").setAttribute("aria-label", chart.title);
}

function renderChartSummary(chart) {
    const box = byId("chart-summary");
    if (!chart.summary) {
        box.hidden = true;
        return;
    }
    box.hidden = false;
    byId("chart-summary-text").textContent = chart.summary.sentence;

    const headers = chart.summary.headers.filter((header) => header !== "");
    fillRows(byId("chart-summary-head"), [headers], "th");
    const rows = chart.summary.rows.map((row) => row.slice(0, headers.length));
    fillRows(byId("chart-summary-body"), rows);
}

/* 7. Ask DataLens -------------------------------------------------------- */

const MAX_ANSWERS_SHOWN = 5;
let answerCharts = [];

function setupAsk() {
    byId("ask-form").addEventListener("submit", (event) => {
        event.preventDefault();
        askQuestion(byId("question-input").value);
    });
}

function renderSuggestions(questions) {
    const container = byId("suggestions");
    container.replaceChildren();
    questions.forEach((question) => container.appendChild(createSuggestionButton(question)));
}

function createSuggestionButton(question) {
    const button = createElement("button", "suggestion", question);
    button.type = "button";
    button.addEventListener("click", () => {
        byId("question-input").value = question;
        askQuestion(question);
    });
    return button;
}

async function askQuestion(question) {
    question = question.trim();
    const area = byId("answer-area");
    if (!question) {
        byId("question-input").focus();
        return;
    }

    // Show a loading card at the top while we wait.
    const card = createElement("article", "answer");
    card.appendChild(createElement("div", "answer-question", question));
    const loading = createElement("div", "answer-loading");
    loading.appendChild(createElement("span", "spinner"));
    loading.appendChild(createElement("span", null, "Calculating…"));
    card.appendChild(loading);
    area.prepend(card);
    byId("ask-button").disabled = true;

    try {
        const answer = await requestJson("/api/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: question }),
        });
        fillAnswerCard(card, question, answer);
        byId("question-input").value = "";
    } catch (error) {
        card.classList.add("is-error");
        loading.replaceWith(createElement("p", "answer-text", error.message));
    } finally {
        byId("ask-button").disabled = false;
    }

    // Keep only the most recent answers on screen.
    while (area.children.length > MAX_ANSWERS_SHOWN) {
        area.lastElementChild.remove();
    }
}

function fillAnswerCard(card, question, answer) {
    card.replaceChildren();
    if (!answer.understood) card.classList.add("not-understood");

    card.appendChild(createElement("div", "answer-question", question));
    card.appendChild(createElement("p", "answer-text", answer.answer));

    if (answer.details.length) {
        const list = createElement("ul", "answer-details");
        answer.details.forEach((detail) => list.appendChild(createElement("li", null, detail)));
        card.appendChild(list);
    }

    if (answer.suggestions.length) {
        const suggestions = createElement("div", "suggestions");
        answer.suggestions.forEach((suggestion) => suggestions.appendChild(createSuggestionButton(suggestion)));
        card.appendChild(suggestions);
    }

    if (answer.chart && chartsAvailable()) {
        const box = createElement("div", "answer-chart");
        const canvas = document.createElement("canvas");
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", "Chart for this answer");
        box.appendChild(canvas);
        card.appendChild(box);
        drawAnswerChart(canvas, answer.chart);
    }

    if (answer.table) {
        const scroll = createElement("div", "table-scroll");
        const table = createElement("table", "data-table compact");
        const head = document.createElement("thead");
        const body = document.createElement("tbody");
        fillRows(head, [answer.table.headers], "th");
        fillRows(body, answer.table.rows.map((row) => row.map(String)));
        table.append(head, body);
        scroll.appendChild(table);
        card.appendChild(scroll);
    }

    if (answer.explanation) {
        card.appendChild(createElement("p", "answer-explanation", "How this was calculated: " + answer.explanation));
    }
}

function drawAnswerChart(canvas, chart) {
    // Remove charts whose answer cards are no longer on the page.
    answerCharts = answerCharts.filter((item) => {
        if (!document.body.contains(item.canvas)) {
            item.destroy();
            return false;
        }
        return true;
    });

    let config;
    if (chart.type === "scatter") {
        config = {
            type: "scatter",
            data: { datasets: [{ data: chart.points, backgroundColor: "rgba(49, 87, 213, 0.55)", pointRadius: 4 }] },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 250 },
                plugins: {
                    legend: { display: false },
                    tooltip: { callbacks: { label: (c) => `${chart.x_label}: ${formatNumber(c.parsed.x)}, ${chart.y_label}: ${formatNumber(c.parsed.y)}` } },
                },
                scales: {
                    x: { title: { display: true, text: chart.x_label }, grid: { color: "#EEF1F6" } },
                    y: { title: { display: true, text: chart.y_label }, grid: { color: "#EEF1F6" } },
                },
            },
        };
    } else {
        config = buildChartConfig(chart.type, chart.labels, chart.values, { label: chart.label, currency: chart.currency });
    }
    answerCharts.push(new Chart(canvas, config));
}

/* 8. Start-up ------------------------------------------------------------ */

document.addEventListener("DOMContentLoaded", () => {
    setupNavigation();
    setupUpload();
    setupTableControls();
    setupChartControlEvents();
    setupAsk();
});
