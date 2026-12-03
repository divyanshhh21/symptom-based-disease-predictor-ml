const symptomGrid = document.getElementById("symptomGrid");
const searchInput = document.getElementById("searchInput");
const clearBtn = document.getElementById("clearBtn");
const symptomForm = document.getElementById("symptomForm");
const selectedBar = document.getElementById("selectedBar");
const selectedCount = document.getElementById("selectedCount");
const selectedTags = document.getElementById("selectedTags");
const resultsSection = document.getElementById("resultsSection");
const resultsList = document.getElementById("resultsList");
const modelStats = document.getElementById("modelStats");

// Initialize and train the Bernoulli Naive Bayes classifier on page load
const classifier = new BernoulliNaiveBayes(1.0);
const evalMetrics = classifier.trainAndEvaluate(TRAINING_DATA, ALL_SYMPTOMS);

if (modelStats) {
  modelStats.textContent = `Model: Bernoulli Naive Bayes (Laplace α=1.0) | Dataset: ${evalMetrics.totalSamples} cases (${evalMetrics.trainSamples} train / ${evalMetrics.testSamples} test) | Test Accuracy: ${evalMetrics.accuracy}%`;
}

const selectedSymptoms = new Set();

function formatLabel(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function renderSymptomCheckboxes(filterText = "") {
  const query = filterText.trim().toLowerCase();
  symptomGrid.innerHTML = "";

  const filtered = ALL_SYMPTOMS.filter((symptom) =>
    symptom.toLowerCase().includes(query)
  );

  if (filtered.length === 0) {
    symptomGrid.innerHTML = "<p style='padding: 8px; color: #666;'>No matching symptoms found.</p>";
    return;
  }

  filtered.forEach((symptom) => {
    const label = document.createElement("label");
    label.className = "symptom-item";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = symptom;
    checkbox.checked = selectedSymptoms.has(symptom);

    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        selectedSymptoms.add(symptom);
      } else {
        selectedSymptoms.delete(symptom);
      }
      updateSelectedBar();
    });

    const span = document.createElement("span");
    span.textContent = formatLabel(symptom);

    label.appendChild(checkbox);
    label.appendChild(span);
    symptomGrid.appendChild(label);
  });
}

function updateSelectedBar() {
  selectedCount.textContent = selectedSymptoms.size;

  if (selectedSymptoms.size === 0) {
    selectedBar.classList.add("hidden");
    selectedTags.innerHTML = "";
    return;
  }

  selectedBar.classList.remove("hidden");
  selectedTags.innerHTML = "";

  selectedSymptoms.forEach((symptom) => {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = formatLabel(symptom);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.textContent = "×";
    removeBtn.title = "Remove symptom";
    removeBtn.addEventListener("click", () => {
      selectedSymptoms.delete(symptom);
      updateSelectedBar();
      renderSymptomCheckboxes(searchInput.value);
    });

    tag.appendChild(removeBtn);
    selectedTags.appendChild(tag);
  });
}

function runPrediction() {
  if (selectedSymptoms.size === 0) {
    alert("Please select at least one symptom first.");
    return;
  }

  const userList = Array.from(selectedSymptoms);
  const predictions = classifier.predictProba(userList);
  renderResults(predictions, userList);
}

function renderResults(predictions, userList) {
  resultsSection.classList.remove("hidden");
  resultsList.innerHTML = "";

  const topMatches = predictions.filter((p) => p.probability >= 0.01).slice(0, 5);
  const selectedFormatted = userList.map(formatLabel).join(", ");

  topMatches.forEach((item) => {
    const info = DISEASE_INFO[item.disease] || { description: "", advice: "" };
    const pct = (item.probability * 100).toFixed(1);

    const card = document.createElement("div");
    card.className = "result-item";

    card.innerHTML = `
      <div class="result-header">
        <span class="result-title">${item.disease}</span>
        <span class="match-badge">Posterior Probability: ${pct}%</span>
      </div>
      <p class="result-desc">${info.description}</p>
      <div class="result-meta">
        <p><strong>Input Features:</strong> ${selectedFormatted}</p>
        <p><strong>General Guidance:</strong> ${info.advice}</p>
      </div>
    `;

    resultsList.appendChild(card);
  });

  resultsSection.scrollIntoView({ behavior: "smooth" });
}

searchInput.addEventListener("input", (e) => {
  renderSymptomCheckboxes(e.target.value);
});

clearBtn.addEventListener("click", () => {
  selectedSymptoms.clear();
  searchInput.value = "";
  updateSelectedBar();
  renderSymptomCheckboxes();
  resultsSection.classList.add("hidden");
});

symptomForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

renderSymptomCheckboxes();
