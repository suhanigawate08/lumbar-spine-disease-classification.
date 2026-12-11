// DOM Elements
const patientNameInput = document.getElementById('patientName');
const ageInput = document.getElementById('age');
const genderSelect = document.getElementById('gender');
const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const imagePreview = document.getElementById('imagePreview');
const previewImg = document.getElementById('previewImg');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultsSection = document.getElementById('resultsSection');
const precautionsSection = document.getElementById('precautionsSection');
const loadingOverlay = document.getElementById('loadingOverlay');
const toastContainer = document.getElementById('toastContainer');

// Patient Data
let currentPatient = {};
let uploadedImage = null;

// Mock Disease Data
const diseases = [
    { name: 'Normal', severity: 'normal', precautions: ['Maintain correct posture', 'Exercise regularly'] },
    { name: 'Scoliosis', severity: 'moderate', precautions: ['Wear supportive brace', 'Physical therapy', 'Avoid heavy lifting'] },
    { name: 'Spondylolisthesis', severity: 'severe', precautions: ['Rest and avoid strenuous activity', 'Pain management', 'Surgical consultation'] }
];

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
});

// Event Listeners
function setupEventListeners() {
    // File upload
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('drop', handleDrop);
    fileInput.addEventListener('change', handleFileSelect);

    // Analyze button
    analyzeBtn.addEventListener('click', analyzeImage);

    // Download report
    document.getElementById('downloadReport').addEventListener('click', generatePDF);
}

// File Upload Handlers
function handleDragOver(e) {
    e.preventDefault();
    uploadArea.style.borderColor = '#00d4ff';
    uploadArea.style.background = 'rgba(0, 212, 255, 0.1)';
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.style.borderColor = 'rgba(0, 212, 255, 0.5)';
    uploadArea.style.background = 'rgba(255, 255, 255, 0.02)';
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showToast('Please select a valid image file', 'error');
        return;
    }

    uploadedImage = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImg.src = e.target.result;
        imagePreview.style.display = 'block';
        showToast('Image uploaded successfully', 'success');
    };
    reader.readAsDataURL(file);
}

// Analyze Image
function analyzeImage() {
    // Validate inputs
    const patientName = patientNameInput.value.trim();
    const age = ageInput.value.trim();
    const gender = genderSelect.value;

    if (!patientName) {
        showToast('Please enter patient name', 'error');
        patientNameInput.focus();
        return;
    }

    if (!age || isNaN(age) || age < 1 || age > 120) {
        showToast('Please enter a valid age (1-120)', 'error');
        ageInput.focus();
        return;
    }

    if (!gender) {
        showToast('Please select gender', 'error');
        genderSelect.focus();
        return;
    }

    if (!uploadedImage) {
        showToast('Please upload an X-ray image', 'error');
        return;
    }

    // Save patient data
    currentPatient = {
        name: patientName,
        age: age,
        gender: gender
    };

    // Show loading
    loadingOverlay.style.display = 'flex';
    document.getElementById('loadingText').textContent = "Consulting AI Models...";
    analyzeBtn.disabled = true;

    // Convert image to base64 and call the backend
    const reader = new FileReader();
    reader.onload = async (e) => {
        const base64Image = e.target.result;

        try {
            const response = await fetch('http://localhost:5000/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    image: base64Image
                })
            });

            if (!response.ok) {
                throw new Error(`API request failed: ${response.status}`);
            }

            const result = await response.json();

            if (result.error) {
                throw new Error(result.error);
            }

            // Create diagnosis object for displayResults
            const diagnosis = {
                name: result.disease,
                severity: result.severity,
                precautions: result.precautions
            };

            setTimeout(() => {
                displayResults(diagnosis, result.confidence);
                loadingOverlay.style.display = 'none';
                analyzeBtn.disabled = false;
                showToast('Analysis completed successfully', 'success');
            }, 1500); // Artificial delay for premium feel

        } catch (error) {
            console.error('Prediction error:', error);
            showToast('Error analyzing image. Please try again.', 'error');
            loadingOverlay.style.display = 'none';
            analyzeBtn.disabled = false;
        }
    };

    reader.readAsDataURL(uploadedImage);
}

// Display Results
function displayResults(diagnosis, confidence) {
    // Update result display
    document.getElementById('resultName').textContent = currentPatient.name;
    document.getElementById('resultAge').textContent = currentPatient.age;
    document.getElementById('resultGender').textContent = currentPatient.gender;
    document.getElementById('diseaseName').textContent = diagnosis.name;
    document.getElementById('confidenceScore').textContent = `${confidence}%`;
    
    // Progress bar
    document.getElementById('progressFill').style.width = `${confidence}%`;
    
    // Severity
    const severityEl = document.getElementById('severityIndicator');
    severityEl.className = `severity ${diagnosis.severity}`;
    severityEl.textContent = `Severity: ${diagnosis.severity.charAt(0).toUpperCase() + diagnosis.severity.slice(1)}`;

    // Precautions
    const precautionsList = document.getElementById('precautionsList');
    precautionsList.innerHTML = '';
    diagnosis.precautions.forEach(precaution => {
        const li = document.createElement('li');
        const icon = document.createElement('i');
        icon.className = 'fas fa-check-circle';
        li.appendChild(icon);
        li.appendChild(document.createTextNode(` ${precaution}`));
        precautionsList.appendChild(li);
    });

    // Show sections with animation
    resultsSection.style.display = 'block';
    precautionsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// PDF Generation
function generatePDF() {
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF();

    // Header
    doc.setFillColor(48, 43, 99);
    doc.rect(0, 0, 210, 40, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(22);
    doc.text('AI SPINE CARE CENTER', 105, 20, { align: 'center' });
    doc.setFontSize(10);
    doc.text('ADVANCED DIAGNOSTIC RADIOLOGY REPORT', 105, 30, { align: 'center' });

    // Patient Details
    doc.setTextColor(0, 0, 0);
    doc.setFontSize(14);
    doc.text('PATIENT INFORMATION', 20, 60);
    doc.setLineWidth(0.5);
    doc.line(20, 62, 190, 62);
    
    doc.setFontSize(12);
    doc.text(`Name: ${currentPatient.name}`, 20, 85);
    doc.text(`Age: ${currentPatient.age}`, 20, 95);
    doc.text(`Gender: ${currentPatient.gender}`, 20, 105);
    doc.text(`Date: ${new Date().toLocaleDateString()}`, 20, 115);

    // Diagnosis
    doc.setFontSize(14);
    doc.text('CLINICAL FINDINGS', 20, 135);
    doc.line(20, 137, 190, 137);
    doc.setFontSize(12);
    const diseaseName = document.getElementById('diseaseName').textContent;
    const confidence = document.getElementById('confidenceScore').textContent;
    doc.setFont("helvetica", "bold");
    doc.text(`Detected Condition: ${diseaseName.toUpperCase()}`, 20, 150);
    doc.setFont("helvetica", "normal");
    doc.text(`AI Confidence Level: ${confidence}`, 20, 160);

    // Precautions
    doc.text('RECOMMENDED PRECAUTIONS:', 20, 180);
    const precautions = document.querySelectorAll('#precautionsList li');
    let yPos = 190;
    precautions.forEach((item, index) => {
        const text = item.innerText || item.textContent;
        doc.text(`${index + 1}. ${text}`, 20, yPos);
        yPos += 10;
    });

    // Doctor Section
    doc.text('AI-Assisted Diagnosis', 20, yPos + 10);
    doc.text('Dr. AI Diagnostic System', 20, yPos + 20);
    doc.text('Digital Signature: ____________________', 20, yPos + 30);

    // Disclaimer
    doc.setFontSize(10);
    doc.text('Disclaimer: This report is for educational purposes only and should not be used for clinical diagnosis.', 20, yPos + 50);
    doc.text('Please consult with a qualified medical professional for proper medical advice.', 20, yPos + 60);

    // Save PDF
    doc.save(`spine_report_${currentPatient.name.replace(/\s+/g, '_')}.pdf`);
    showToast('Report downloaded successfully', 'success');
}

// Toast Notifications
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <i class="fas fa-${type === 'success' ? 'check-circle' : 'exclamation-circle'}"></i>
        ${message}
    `;
    
    toastContainer.appendChild(toast);
    
    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// Add slideOut animation
const style = document.createElement('style');
style.textContent = `
@keyframes slideOut {
    from { transform: translateX(0); opacity: 1; }
    to { transform: translateX(100%); opacity: 0; }
}
`;
document.head.appendChild(style);