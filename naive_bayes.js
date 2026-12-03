// Bernoulli Naive Bayes Classifier trained from scratch on TRAINING_DATA
class BernoulliNaiveBayes {
  constructor(alpha = 1.0) {
    this.alpha = alpha; // Laplace smoothing parameter
    this.classes = [];
    this.features = [];
    this.classPriors = {};      // log P(C)
    this.featureLogProbs = {}; // log P(x_i = 1 | C)
    this.complementLogProbs = {}; // log P(x_i = 0 | C)
    this.metrics = {
      trainSamples: 0,
      testSamples: 0,
      accuracy: 0
    };
  }

  fit(records, features) {
    this.features = features;
    const classCounts = {};
    const featureCounts = {};

    records.forEach((rec) => {
      const label = rec.disease;
      if (!classCounts[label]) {
        classCounts[label] = 0;
        featureCounts[label] = {};
        features.forEach((f) => (featureCounts[label][f] = 0));
      }
      classCounts[label] += 1;

      const presentSet = new Set(rec.symptoms);
      presentSet.forEach((sym) => {
        if (featureCounts[label][sym] !== undefined) {
          featureCounts[label][sym] += 1;
        }
      });
    });

    this.classes = Object.keys(classCounts).sort();
    const totalSamples = records.length;

    this.classes.forEach((cls) => {
      const cCount = classCounts[cls];
      this.classPriors[cls] = Math.log(cCount / totalSamples);
      this.featureLogProbs[cls] = {};
      this.complementLogProbs[cls] = {};

      // Bernoulli likelihood with Laplace smoothing: (count(x_i=1, C) + alpha) / (count(C) + 2*alpha)
      const denom = cCount + 2 * this.alpha;
      features.forEach((f) => {
        const p1 = (featureCounts[cls][f] + this.alpha) / denom;
        const p0 = 1 - p1;
        this.featureLogProbs[cls][f] = Math.log(p1);
        this.complementLogProbs[cls][f] = Math.log(p0);
      });
    });
  }

  predictProba(selectedSymptoms) {
    const activeSet = new Set(selectedSymptoms);
    const logScores = {};
    let maxLog = -Infinity;

    this.classes.forEach((cls) => {
      let logProb = this.classPriors[cls];
      this.features.forEach((f) => {
        if (activeSet.has(f)) {
          logProb += this.featureLogProbs[cls][f];
        } else {
          logProb += this.complementLogProbs[cls][f];
        }
      });
      logScores[cls] = logProb;
      if (logProb > maxLog) maxLog = logProb;
    });

    // Log-sum-exp normalization to convert log-posteriors into posterior probabilities
    let sumExp = 0;
    const posteriors = {};
    this.classes.forEach((cls) => {
      const val = Math.exp(logScores[cls] - maxLog);
      posteriors[cls] = val;
      sumExp += val;
    });

    const results = this.classes.map((cls) => ({
      disease: cls,
      probability: posteriors[cls] / sumExp
    }));

    results.sort((a, b) => b.probability - a.probability);
    return results;
  }

  predict(selectedSymptoms) {
    return this.predictProba(selectedSymptoms)[0].disease;
  }

  // Deterministic 80/20 train-test evaluation split
  trainAndEvaluate(allRecords, features) {
    const trainSet = [];
    const testSet = [];

    allRecords.forEach((rec, idx) => {
      if (idx % 5 === 0) {
        testSet.push(rec);
      } else {
        trainSet.push(rec);
      }
    });

    // Evaluate on held-out 20% test split
    this.fit(trainSet, features);
    let correct = 0;
    testSet.forEach((rec) => {
      if (this.predict(rec.symptoms) === rec.disease) {
        correct += 1;
      }
    });

    const testAccuracy = ((correct / testSet.length) * 100).toFixed(1);

    // Refit on full dataset for deployment inference
    this.fit(allRecords, features);

    this.metrics = {
      trainSamples: trainSet.length,
      testSamples: testSet.length,
      totalSamples: allRecords.length,
      accuracy: testAccuracy
    };

    return this.metrics;
  }
}
