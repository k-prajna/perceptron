// --- 1. Perceptron Logic ---
class Perceptron {
    constructor(learningRate = 0.01, nIters = 1000) {
        this.lr = learningRate;
        this.nIters = nIters;
        this.weights = [0, 0];
        this.bias = 0;
        this.accuracies = [];
    }

    activation(x) {
        return x >= 0 ? 1 : 0;
    }

    predict(inputs) {
        let linearOutput = (inputs[0] * this.weights[0]) + (inputs[1] * this.weights[1]) + this.bias;
        return this.activation(linearOutput);
    }

    fit(X, y) {
        this.weights = [Math.random() - 0.5, Math.random() - 0.5];
        this.bias = Math.random() - 0.5;
        this.accuracies = [];

        for (let i = 0; i < this.nIters; i++) {
            let correct = 0;
            for (let j = 0; j < X.length; j++) {
                let prediction = this.predict(X[j]);
                if (prediction === y[j]) correct++;
                let error = y[j] - prediction;
                this.weights[0] += this.lr * error * X[j][0];
                this.weights[1] += this.lr * error * X[j][1];
                this.bias += this.lr * error;
            }
            this.accuracies.push(correct / X.length);
        }
    }
}

// --- 2. Data & App State ---
const perceptron = new Perceptron(0.1, 800);
let rawData = [];
let trainingData = { X: [], y: [] };
const canvas = document.getElementById('vizCanvas');
const ctx = canvas.getContext('2d');

function generateData(count = 150) {
    rawData = [];
    trainingData = { X: [], y: [] };

    for (let i = 0; i < count; i++) {
        let gpa = Math.random() * 4.0;
        let score = Math.random() * 100;
        // Logic: Students with high GPA and Score are admitted
        // Rule: roughly GPA > 2.5 and Score > 60, combined
        let admitted = (gpa * 20 + score) > 130 ? 1 : 0;

        rawData.push({ gpa, score, admitted });
        trainingData.X.push([gpa / 4.0, score / 100]); // Normalize
        trainingData.y.push(admitted);
    }
}

// --- 3. Visualization ---
function draw() {
    canvas.width = canvas.parentElement.offsetWidth;
    canvas.height = canvas.parentElement.offsetHeight;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const mapX = (gpa) => (gpa / 4.0) * (w - 40) + 20;
    const mapY = (score) => h - ((score / 100) * (h - 40) + 20);

    // Draw Scatter
    rawData.forEach(p => {
        const x = mapX(p.gpa);
        const y = mapY(p.score);
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fillStyle = p.admitted ? 'rgba(34, 197, 94, 0.4)' : 'rgba(239, 68, 68, 0.4)';
        ctx.fill();
    });

    // Draw Decision Boundary
    if (perceptron.weights[1] !== 0) {
        // w1*x1 + w2*x2 + b = 0
        let w1 = perceptron.weights[0];
        let w2 = perceptron.weights[1];
        let b = perceptron.bias;

        let y1 = (-b) / w2;                  // at x1=0
        let y2 = (-(w1 * 1.0 + b)) / w2;     // at x1=1

        ctx.beginPath();
        ctx.moveTo(mapX(0), mapY(y1 * 100));
        ctx.lineTo(mapX(4.0), mapY(y2 * 100));
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 5]);
        ctx.stroke();
        ctx.setLineDash([]);
    }
}

// --- 4. User Interaction & Feedback ---
document.getElementById('predict-btn').addEventListener('click', () => {
    const gpa = parseFloat(document.getElementById('gpa').value);
    const score = parseFloat(document.getElementById('score').value);

    // Inputs (Normalized 0-1)
    const inputs = [gpa / 4.0, score / 100];

    // Calculate raw activation value (z) for "Score"
    let w1 = perceptron.weights[0];
    let w2 = perceptron.weights[1];
    let b = perceptron.bias;

    // Calculate Weighted Contribution Breakdown
    let totalWeightAbs = Math.abs(w1) + Math.abs(w2);
    let gpaWeightNorm = Math.abs(w1) / totalWeightAbs;
    let scoreWeightNorm = Math.abs(w2) / totalWeightAbs;

    // Display roughly how much each factor contributes to the decision
    // We scale this to be visually understandable (0-100 range)
    let gpaContribution = (inputs[0] * gpaWeightNorm) * 100;
    let scoreContribution = (inputs[1] * scoreWeightNorm) * 100;

    // Update Breakdown DOM if it exists
    const gpaScoreEl = document.getElementById('user-gpa-score');
    const examScoreEl = document.getElementById('user-exam-score');
    if (gpaScoreEl) gpaScoreEl.innerText = gpaContribution.toFixed(1);
    if (examScoreEl) examScoreEl.innerText = scoreContribution.toFixed(1);

    // Calculate Eligibility Percentage (Sigmoid of z)
    let z = (inputs[0] * w1) + (inputs[1] * w2) + b;
    let probability = 1 / (1 + Math.exp(-z));
    let percentage = Math.round(probability * 100);

    // Hard Prediction
    const prediction = perceptron.predict(inputs);

    const resultBox = document.getElementById('result');
    const title = resultBox.querySelector('.status-title');
    const desc = resultBox.querySelector('.status-desc');
    const feedback = document.getElementById('feedback-detail');
    const feedbackText = document.getElementById('feedback-text');
    const scoreVal = document.getElementById('score-val');
    const scoreFill = document.getElementById('score-fill');

    resultBox.classList.remove('hidden', 'admitted', 'rejected');

    // Update Score Bar
    if (scoreVal) scoreVal.innerText = percentage + "%";
    if (scoreFill) scoreFill.style.width = percentage + "%";

    // Feedback Header Element
    const feedbackHeader = document.getElementById('feedback-header');

    if (prediction === 1) {
        resultBox.classList.add('admitted');
        title.innerText = "Eligible for Admission";
        desc.innerText = "Congratulations! Your profile meets our criteria.";
        feedback.classList.remove('hidden'); // Show positive feedback too

        if (feedbackHeader) feedbackHeader.innerText = "Why you are Eligible:";

        // Positive Reasoning
        if (gpaContribution > scoreContribution) {
            feedbackText.innerHTML = `Your <b>Strong GPA</b> (${gpa}) is the main factor driving your high eligibility score.`;
        } else if (scoreContribution > gpaContribution) {
            feedbackText.innerHTML = `Your <b>High Exam Score</b> (${score}) compensated for other factors, securing your seat.`;
        } else {
            feedbackText.innerHTML = "You have a <b>Balanced Profile</b> with good performance in both GPA and Entrance Exam.";
        }

    } else {
        resultBox.classList.add('rejected');
        title.innerText = "Not Eligible";
        desc.innerText = "Your weighted score is below the required threshold.";
        feedback.classList.remove('hidden');

        if (feedbackHeader) feedbackHeader.innerText = "Reason for Rejection:";

        // FEEDBACK LOGIC
        // w1*x1 + w2*x2 + b = 0 => find required x1 or x2
        let currentScoreNorm = score / 100;
        let requiredGpaNorm = -(w2 * currentScoreNorm + b) / w1;
        let requiredGpa = requiredGpaNorm * 4.0;

        let currentGpaNorm = gpa / 4.0;
        let requiredScoreNorm = -(w1 * currentGpaNorm + b) / w2;
        let requiredScore = requiredScoreNorm * 100;

        if (requiredGpa <= 4.0 && requiredGpa > 0) {
            feedbackText.innerHTML = `Required GPA for this Exam Score: <b style="color: #fff">${requiredGpa.toFixed(2)}</b> (Current: ${gpa})`;
        } else if (requiredScore <= 100 && requiredScore > 0) {
            feedbackText.innerHTML = `Required Exam Score for this GPA: <b style="color: #fff">${Math.ceil(requiredScore)}</b> (Current: ${score})`;
        } else {
            feedbackText.innerHTML = "Both GPA and Exam Score need significant improvement.";
        }
    }

    // Visualize
    draw();
    const x = (gpa / 4.0) * (canvas.width - 40) + 20;
    const y = canvas.height - ((score / 100) * (canvas.height - 40) + 20);
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fillStyle = prediction === 1 ? '#22c55e' : '#ef4444';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 3;
    ctx.stroke();
});

document.getElementById('train-btn').addEventListener('click', () => {
    generateData();
    perceptron.fit(trainingData.X, trainingData.y);
    updateStatsAndWeights();
    draw();

    // Model Updated Highlight
    const badge = document.getElementById('model-badge');
    if (badge) {
        badge.classList.add('active');
        badge.innerText = "Model Retrained!";
        setTimeout(() => {
            badge.classList.remove('active');
            badge.innerText = "AI Model Active";
        }, 3000);
    }

    showToast("AI Model Retrained & Criteria Updated!");
});

function updateStatsAndWeights() {
    document.getElementById('accuracy').innerText = Math.round(perceptron.accuracies[perceptron.accuracies.length - 1] * 100) + "%";
    document.getElementById('epochs').innerText = perceptron.nIters;

    let totalWeight = Math.abs(perceptron.weights[0]) + Math.abs(perceptron.weights[1]);
    let gpaW = Math.round((Math.abs(perceptron.weights[0]) / totalWeight) * 100);
    let scoreW = 100 - gpaW;

    document.getElementById('weight-gpa').innerText = gpaW;
    document.getElementById('weight-score').innerText = scoreW;
}


// --- 5. Authentication System & CAPTCHA ---
const views = {
    login: document.getElementById('login-view'),
    signup: document.getElementById('signup-view'),
    dashboard: document.getElementById('dashboard-view'),
    leaderboard: document.getElementById('leaderboard-view')
};

let captchaSolution = 0;

function generateCaptcha() {
    let a = Math.floor(Math.random() * 10);
    let b = Math.floor(Math.random() * 10);
    captchaSolution = a + b;

    const elements = document.querySelectorAll('.captcha-q');
    elements.forEach(el => el.innerText = `${a} + ${b} = ?`);

    // Clear inputs
    const logCap = document.getElementById('login-captcha-a');
    if (logCap) logCap.value = '';
    const signCap = document.getElementById('signup-captcha-a');
    if (signCap) signCap.value = '';
}

function switchView(viewName) {
    Object.values(views).forEach(v => v.classList.remove('active'));
    views[viewName].classList.add('active');
    if (viewName === 'login' || viewName === 'signup') {
        generateCaptcha();
    }
}

// Navigation Events
document.getElementById('go-to-signup').addEventListener('click', () => switchView('signup'));
document.getElementById('go-to-login').addEventListener('click', () => switchView('login'));
document.getElementById('logout-btn').addEventListener('click', () => {
    localStorage.removeItem('currentUser');
    switchView('login');
});

// Signup Logic
document.getElementById('signup-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const reg = document.getElementById('signup-reg').value;
    const ans = parseInt(document.getElementById('signup-captcha-a').value);

    if (ans !== captchaSolution) {
        showToast("Incorrect Captcha!");
        generateCaptcha();
        return;
    }

    if (localStorage.getItem('user_' + reg)) {
        showToast("User already exists! Please login.");
        return;
    }

    localStorage.setItem('user_' + reg, JSON.stringify({ reg }));
    showToast("Account created! Please login.");
    switchView('login');
});

// Login Logic
document.getElementById('login-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const reg = document.getElementById('login-reg').value;
    const ans = parseInt(document.getElementById('login-captcha-a').value);

    if (ans !== captchaSolution) {
        showToast("Incorrect Captcha!");
        generateCaptcha();
        return;
    }

    const user = JSON.parse(localStorage.getItem('user_' + reg));

    if (user) {
        localStorage.setItem('currentUser', reg);
        document.getElementById('user-display').innerText = reg;
        switchView('dashboard');

        // Initial Draw on Login
        setTimeout(() => {
            generateData();
            perceptron.fit(trainingData.X, trainingData.y);
            draw();
            updateStatsAndWeights();
        }, 100);

    } else {
        showToast("Registration ID not found! Try DEMO001");
    }
});

// Toast Notification
function showToast(msg) {
    const toast = document.getElementById('toast');
    toast.innerText = msg;
    toast.classList.remove('hidden');
    setTimeout(() => toast.classList.add('hidden'), 3000);
}

// Initial Check
if (!localStorage.getItem('user_DEMO001')) {
    localStorage.setItem('user_DEMO001', JSON.stringify({ reg: 'DEMO001' }));
}

if (localStorage.getItem('currentUser')) {
    document.getElementById('user-display').innerText = localStorage.getItem('currentUser');
    switchView('dashboard');
    generateData();
    perceptron.fit(trainingData.X, trainingData.y);
    setTimeout(() => { draw(); updateStatsAndWeights(); }, 500);
} else {
    // Pre-fill login for convenience
    document.getElementById('login-reg').value = 'DEMO001';
    switchView('login');
}

// --- 6. Leaderboard Logic ---
let studentList = [
    { name: "Alice (Demo)", gpa: 3.8, score: 85 },
    { name: "Bob (Demo)", gpa: 2.2, score: 60 },
    { name: "Charlie (Demo)", gpa: 3.5, score: 72 }
];

function updateLeaderboard() {
    const tbody = document.getElementById('leaderboard-body');
    tbody.innerHTML = '';

    // Calculate Scores & Sort
    const rankedStudents = studentList.map(s => {
        // Calculate Eligibility % using current Perceptron weights
        let w1 = perceptron.weights[0];
        let w2 = perceptron.weights[1];
        let b = perceptron.bias;

        let inputs = [s.gpa / 4.0, s.score / 100];
        let z = (inputs[0] * w1) + (inputs[1] * w2) + b;
        let probability = 1 / (1 + Math.exp(-z));
        let percentage = Math.round(probability * 100);
        let prediction = perceptron.predict(inputs); // 1 or 0

        return { ...s, percentage, prediction };
    }).sort((a, b) => b.percentage - a.percentage);

    // Render Rows
    rankedStudents.forEach((s, index) => {
        const tr = document.createElement('tr');

        // Rank Styling
        let rankClass = '';
        if (index === 0) rankClass = 'rank-1';
        if (index === 1) rankClass = 'rank-2';
        if (index === 2) rankClass = 'rank-3';

        tr.innerHTML = `
            <td class="${rankClass}">#${index + 1}</td>
            <td>${s.name}</td>
            <td>${s.gpa}</td>
            <td>${s.score}</td>
            <td>
                <div class="score-bar" style="width: 80px; height: 6px; display: inline-block; vertical-align: middle; margin-right: 5px;">
                    <div class="score-fill" style="width: ${s.percentage}%"></div>
                </div>
                ${s.percentage}%
            </td>
            <td class="status-cell ${s.prediction ? 'qualified' : 'rejected'}">
                ${s.prediction ? 'Qualified' : 'Rejected'}
            </td>
        `;
        tbody.appendChild(tr);
    });
}

// Add Student Form
document.getElementById('add-student-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const name = document.getElementById('lb-name').value;
    const gpa = parseFloat(document.getElementById('lb-gpa').value);
    const score = parseFloat(document.getElementById('lb-score').value);

    studentList.push({ name, gpa, score });
    updateLeaderboard();
    e.target.reset();
    showToast(`${name} added to Leaderboard!`);
});

// Navigation for Leaderboard
document.getElementById('view-lb-btn').addEventListener('click', () => {
    switchView('leaderboard'); // You need to add 'leaderboard' to views object if not dynamic
    updateLeaderboard();
});
document.getElementById('back-to-dash-btn').addEventListener('click', () => switchView('dashboard'));
document.getElementById('lb-logout-btn').addEventListener('click', () => {
    localStorage.removeItem('currentUser');
    switchView('login');
});


// Updated Views Object to include Leaderboard
// We need to redefine 'views' or update it since it was const earlier
// Checking line 228 of original file... it was const.
// We will just patch the 'switchView' function to handle 'leaderboard' or update the object if accessible.
// Since 'views' is const, we can't reassign it, but we can add properties to it if it wasn't frozen.
// Start of file change request likely needs to address this.
// Assuming 'views' was defined around line 228-232.
// Let's modify the 'views' definition instead in a wider replacement or strict patch.

