const API_URL = 'http://127.0.0.1:5000/predecir';

let currentImage = null;
let currentResults = null;

// ===== NAVEGACIÓN =====
function goToPrediction() {
    document.getElementById('homeView').classList.remove('active');
    document.getElementById('predictionView').classList.add('active');
}

function goToHome() {
    document.getElementById('predictionView').classList.remove('active');
    document.getElementById('homeView').classList.add('active');
    resetForm();
}

// ===== UPLOAD DE IMAGEN =====
function handleImageSelect(event) {
    const file = event.target.files[0];
    if (file) {
        loadImage(file);
    }
}

function loadImage(file) {
    if (!file.type.startsWith('image/')) {
        showError('Por favor selecciona una imagen válida');
        return;
    }

    currentImage = file;
    const reader = new FileReader();
    reader.onload = function(e) {
        document.getElementById('previewImage').src = e.target.result;
        document.getElementById('previewContainer').style.display = 'block';
        document.getElementById('uploadArea').style.display = 'none';
        document.getElementById('predictBtn').disabled = false;
        hideError();
    };
    reader.readAsDataURL(file);
}

function removeImage() {
    currentImage = null;
    document.getElementById('imageInput').value = '';
    document.getElementById('previewContainer').style.display = 'none';
    document.getElementById('uploadArea').style.display = 'block';
    document.getElementById('predictBtn').disabled = true;
}

// Click en área de upload
document.getElementById('uploadArea')?.addEventListener('click', function() {
    document.getElementById('imageInput').click();
});

// Drag and drop
document.getElementById('uploadArea')?.addEventListener('dragover', function(e) {
    e.preventDefault();
    this.style.background = '#e0e7ff';
});

document.getElementById('uploadArea')?.addEventListener('dragleave', function(e) {
    e.preventDefault();
    this.style.background = '#f5f7fa';
});

document.getElementById('uploadArea')?.addEventListener('drop', function(e) {
    e.preventDefault();
    this.style.background = '#f5f7fa';
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        loadImage(files[0]);
    }
});

// ===== PREDICCIÓN =====
async function predictImage() {
    if (!currentImage) {
        showError('Por favor selecciona una imagen');
        return;
    }

    showLoading(true);
    hideError();

    try {
        const formData = new FormData();
        formData.append('imagen', currentImage);

        console.log('Enviando a:', API_URL);
        
        const response = await fetch(API_URL, {
            method: 'POST',
            body: formData,
            mode: 'cors',
            credentials: 'omit'
        });

        console.log('Respuesta status:', response.status);

        if (!response.ok) {
            const errorText = await response.text();
            console.error('Error response:', errorText);
            throw new Error(`Error ${response.status}: ${errorText}`);
        }

        const data = await response.json();
        console.log('Datos recibidos:', data);
        currentResults = data;
        displayResults(data);

    } catch (error) {
        console.error('Error completo:', error);
        showError('Error: ' + error.message + '. Verifica que el backend esté ejecutándose en http://127.0.0.1:5000');
    } finally {
        showLoading(false);
    }
}

// ===== MOSTRAR RESULTADOS =====
function displayResults(data) {
    console.log('displayResults - data:', data);
    
    // Resultado Híbrido
    const hybrid = data.hibrido || data['Híbrido'] || data['Hibrido'] || data['hybrid'];
    console.log('hybrid:', hybrid);
    
    if (hybrid) {
        const hybridClass = hybrid.predicted_class || hybrid.prediccion || '-';
        document.getElementById('hybridPred').textContent = hybridClass;
        
        // Obtener la confianza del modelo híbrido (probabilidad de la clase predicha)
        const hybridProbs = hybrid.probabilities || hybrid.probabilidades || {};
        const hybridConf = hybridProbs[hybridClass] || 0;
        document.getElementById('hybridConf').textContent = (hybridConf * 100).toFixed(2) + '%';
    }

    // Modelos individuales
    const modelsResults = document.getElementById('modelsResults');
    modelsResults.innerHTML = '';

    const individualModels = data.individual_models || {};
    const modelNames = ['DeiT.pth', 'DenseNet.pth', 'Inception.pth', 'ResNet.pth', 'ViT.pth'];
    const metrics = {
        'DeiT.pth': { mcc: '91.79%', auc: '99.05%' },
        'DenseNet.pth': { mcc: '90.06%', auc: '98.81%' },
        'Inception.pth': { mcc: '90.02%', auc: '99.15%' },
        'ResNet.pth': { mcc: '91.82%', auc: '99.29%' },
        'ViT.pth': { mcc: '90.97%', auc: '98.72%' }
    };

    modelNames.forEach(modelName => {
        const modelData = individualModels[modelName];
        if (modelData) {
            const div = document.createElement('div');
            div.className = 'model-result';
            
            const pred = modelData.predicted_class || '-';
            const probs = modelData.probabilities || {};
            const conf = probs[pred] || 0;
            const confStr = (conf * 100).toFixed(2) + '%';
            const modelMetrics = metrics[modelName] || { mcc: '-', auc: '-' };

            let probsHtml = `
                <h3>${modelName.replace('.pth', '')}</h3>
                <p><strong>Predicción:</strong> ${pred}</p>
                <p><strong>Confianza:</strong> ${confStr}</p>
                <p><strong>MCC:</strong> ${modelMetrics.mcc}</p>
                <p><strong>AUC:</strong> ${modelMetrics.auc}</p>
            `;

            // Agregar probabilidades de todas las enfermedades
            if (Object.keys(probs).length > 0) {
                probsHtml += '<div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid #ddd;"><p style="margin: 0 0 10px 0; font-weight: bold; font-size: 0.9rem;">Probabilidades por Enfermedad:</p>';
                for (const [disease, probability] of Object.entries(probs)) {
                    const probPercent = (probability * 100).toFixed(2);
                    probsHtml += `<p style="margin: 5px 0; font-size: 0.9rem;"><strong>${disease}:</strong> ${probPercent}%</p>`;
                }
                probsHtml += '</div>';
            }

            div.innerHTML = probsHtml;
            modelsResults.appendChild(div);
        }
    });

    document.getElementById('resultsContainer').style.display = 'block';
}

// ===== REPORTES =====
function downloadReport() {
    if (!currentResults) {
        showError('No hay resultados');
        return;
    }

    const { jsPDF } = window.jspdf;
    const doc = new jsPDF();
    
    let yPosition = 20;
    const pageWidth = doc.internal.pageSize.getWidth();
    const pageHeight = doc.internal.pageSize.getHeight();
    const margin = 15;
    const maxWidth = pageWidth - (margin * 2);

    // Título
    doc.setFontSize(24);
    doc.setTextColor(0, 102, 204);
    doc.text('EYERES', margin, yPosition);
    doc.setFontSize(10);
    doc.setTextColor(100, 100, 100);
    doc.text('Sistema de Predicción de Imágenes de Ojos', margin, yPosition + 8);

    yPosition += 20;

    // Fecha
    doc.setFontSize(9);
    doc.setTextColor(150, 150, 150);
    const timestamp = new Date().toLocaleString('es-ES');
    doc.text(`Fecha: ${timestamp}`, margin, yPosition);

    yPosition += 15;

    // Línea separadora
    doc.setDrawColor(0, 102, 204);
    doc.line(margin, yPosition, pageWidth - margin, yPosition);

    yPosition += 10;

    // Agregar imagen si existe
    const previewImg = document.getElementById('previewImage');
    if (previewImg && previewImg.src) {
        doc.setFontSize(11);
        doc.setTextColor(0, 102, 204);
        doc.text('Imagen Analizada:', margin, yPosition);
        yPosition += 8;

        try {
            const imgWidth = 80;
            const imgHeight = 80;
            doc.addImage(previewImg.src, 'JPEG', margin, yPosition, imgWidth, imgHeight);
            yPosition += imgHeight + 10;
        } catch (e) {
            console.log('No se pudo agregar imagen al PDF');
        }
    }

    // Línea separadora
    doc.setDrawColor(0, 102, 204);
    doc.line(margin, yPosition, pageWidth - margin, yPosition);
    yPosition += 10;

    // Sección Híbrido
    doc.setFontSize(14);
    doc.setTextColor(0, 102, 204);
    doc.text('🎯 PREDICCIÓN FINAL - MODELO HÍBRIDO', margin, yPosition);

    yPosition += 12;

    // Caja de resultado híbrido
    doc.setFillColor(230, 242, 253);
    doc.rect(margin, yPosition - 5, maxWidth, 35, 'F');
    
    doc.setFontSize(11);
    doc.setTextColor(0, 0, 0);
    
    const hybrid = currentResults.hibrido || currentResults['Híbrido'] || currentResults['Hibrido'];
    const hybridClass = hybrid?.predicted_class || '-';
    const hybridProbs = hybrid?.probabilities || {};
    const hybridConf = hybridProbs[hybridClass] || 0;

    doc.text(`Predicción: ${hybridClass}`, margin + 5, yPosition + 5);
    doc.text(`Confianza: ${(hybridConf * 100).toFixed(2)}%`, margin + 5, yPosition + 15);
    doc.text(`MCC: 93.68% | AUC: 99.42%`, margin + 5, yPosition + 25);

    yPosition += 45;

    // Sección Modelos Individuales
    doc.setFontSize(14);
    doc.setTextColor(0, 102, 204);
    doc.text('RESULTADOS DE MODELOS INDIVIDUALES', margin, yPosition);

    yPosition += 12;

    const individualModels = currentResults.individual_models || {};
    const modelNames = ['DeiT.pth', 'DenseNet.pth', 'Inception.pth', 'ResNet.pth', 'ViT.pth'];
    const reportMetrics = {
        'DeiT.pth': { mcc: '91.79%', auc: '99.05%' },
        'DenseNet.pth': { mcc: '90.06%', auc: '98.81%' },
        'Inception.pth': { mcc: '90.02%', auc: '99.15%' },
        'ResNet.pth': { mcc: '91.82%', auc: '99.29%' },
        'ViT.pth': { mcc: '90.97%', auc: '98.72%' }
    };

    modelNames.forEach((modelName, index) => {
        const modelData = individualModels[modelName];
        if (modelData) {
            // Verificar si necesita nueva página
            if (yPosition > pageHeight - 50) {
                doc.addPage();
                yPosition = 20;
            }

            const pred = modelData.predicted_class || '-';
            const probs = modelData.probabilities || {};
            const conf = probs[pred] || 0;
            const modelMetrics = reportMetrics[modelName] || { mcc: '-', auc: '-' };

            // Caja para cada modelo
            doc.setFillColor(245, 245, 245);
            doc.rect(margin, yPosition - 3, maxWidth, 28, 'F');
            
            doc.setFontSize(10);
            doc.setTextColor(0, 102, 204);
            doc.text(`${modelName.replace('.pth', '')}`, margin + 3, yPosition + 3);

            doc.setFontSize(9);
            doc.setTextColor(0, 0, 0);
            doc.text(`Predicción: ${pred}`, margin + 3, yPosition + 10);
            doc.text(`Confianza: ${(conf * 100).toFixed(2)}%`, margin + 3, yPosition + 16);
            doc.text(`MCC: ${modelMetrics.mcc}  |  AUC: ${modelMetrics.auc}`, margin + 3, yPosition + 22);

            yPosition += 32;
        }
    });

    // Footer
    yPosition = pageHeight - 15;
    doc.setFontSize(8);
    doc.setTextColor(150, 150, 150);
    doc.text('Eyeres - Sistema de Predicción de Imágenes de Ojos', margin, yPosition);

    // Descargar
    doc.save('reporte-eyeres.pdf');
}

function viewReport() {
    if (!currentResults) {
        showError('No hay resultados');
        return;
    }

    const previewImg = document.getElementById('previewImage');
    const hybrid = currentResults.hibrido || currentResults['Híbrido'] || currentResults['Hibrido'];
    const hybridClass = hybrid?.predicted_class || '-';
    const hybridProbs = hybrid?.probabilities || {};
    const hybridConf = hybridProbs[hybridClass] || 0;

    let html = `
        <div style="text-align: center; margin-bottom: 30px;">
            <h1 style="color: #0066cc; margin-bottom: 5px;">EYERES</h1>
            <p style="color: #666; margin: 0;">Sistema de Predicción de Imágenes de Ojos</p>
            <p style="color: #999; font-size: 0.9rem; margin-top: 10px;">${new Date().toLocaleString('es-ES')}</p>
        </div>

        <hr style="border: 1px solid #0066cc; margin: 20px 0;">

        ${previewImg && previewImg.src ? `
            <div style="text-align: center; margin: 30px 0;">
                <h3 style="color: #0066cc; margin-bottom: 15px;">Imagen Analizada</h3>
                <img src="${previewImg.src}" style="max-width: 500px; max-height: 500px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);">
            </div>
            <hr style="border: 1px solid #0066cc; margin: 20px 0;">
        ` : ''}

        <div style="background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%); padding: 25px; border-radius: 8px; margin-bottom: 30px; border-left: 4px solid #0066cc;">
            <h2 style="color: #0066cc; margin-top: 0; font-size: 1.4rem;">🎯 PREDICCIÓN FINAL - MODELO HÍBRIDO</h2>
            <div style="font-size: 1.1rem; line-height: 2;">
                <p><strong>Predicción:</strong> <span style="color: #0066cc; font-weight: bold; font-size: 1.3rem;">${hybridClass}</span></p>
                <p><strong>Confianza:</strong> <span style="color: #0066cc; font-weight: bold;">${(hybridConf * 100).toFixed(2)}%</span></p>
                <p><strong>MCC:</strong> 93.68% | <strong>AUC:</strong> 99.42%</p>
            </div>
        </div>

        <h2 style="color: #0066cc; margin-top: 30px; margin-bottom: 20px; border-bottom: 2px solid #0066cc; padding-bottom: 10px;">RESULTADOS DE MODELOS INDIVIDUALES</h2>
    `;

    const individualModels = currentResults.individual_models || {};
    const modelNames = ['DeiT.pth', 'DenseNet.pth', 'Inception.pth', 'ResNet.pth', 'ViT.pth'];
    const reportMetrics = {
        'DeiT.pth': { mcc: '91.79%', auc: '99.05%' },
        'DenseNet.pth': { mcc: '90.06%', auc: '98.81%' },
        'Inception.pth': { mcc: '90.02%', auc: '99.15%' },
        'ResNet.pth': { mcc: '91.82%', auc: '99.29%' },
        'ViT.pth': { mcc: '90.97%', auc: '98.72%' }
    };

    modelNames.forEach(modelName => {
        const modelData = individualModels[modelName];
        if (modelData) {
            const pred = modelData.predicted_class || '-';
            const probs = modelData.probabilities || {};
            const conf = probs[pred] || 0;
            const modelMetrics = reportMetrics[modelName] || { mcc: '-', auc: '-' };

            html += `
                <div style="background: linear-gradient(135deg, #f5f5f5 0%, #e8f4f8 100%); padding: 15px; margin-bottom: 15px; border-radius: 8px; border-left: 3px solid #0066cc;">
                    <h3 style="color: #0066cc; margin-top: 0; margin-bottom: 10px;">${modelName.replace('.pth', '')}</h3>
                    <p style="margin: 5px 0;"><strong>Predicción:</strong> ${pred}</p>
                    <p style="margin: 5px 0;"><strong>Confianza:</strong> ${(conf * 100).toFixed(2)}%</p>
                    <p style="margin: 5px 0;"><strong>MCC:</strong> ${modelMetrics.mcc} | <strong>AUC:</strong> ${modelMetrics.auc}</p>
                </div>
            `;
        }
    });

    document.getElementById('reportContent').innerHTML = html;
    document.getElementById('reportModal').style.display = 'flex';
}

function generateReportHTML() {
    const hybrid = currentResults.hibrido || currentResults['Híbrido'] || currentResults['Hibrido'];
    const timestamp = new Date().toLocaleString('es-ES');

    const hybridClass = hybrid?.predicted_class || '-';
    const hybridProbs = hybrid?.probabilities || {};
    const hybridConf = hybridProbs[hybridClass] || 0;

    let html = `
        <h2>Reporte Eyeres</h2>
        <p><strong>Fecha:</strong> ${timestamp}</p>
        
        <h3>Predicción Final - Modelo Híbrido</h3>
        <div style="background: #f0f0f0; padding: 15px; border-radius: 5px;">
            <p><strong>Predicción:</strong> ${hybridClass}</p>
            <p><strong>Confianza:</strong> ${(hybridConf * 100).toFixed(2)}%</p>
            <p><strong>MCC:</strong> 93.68%</p>
        </div>

        <h3>Modelos Individuales</h3>
    `;

    const individualModels = currentResults.individual_models || {};
    const modelNames = ['DeiT.pth', 'DenseNet.pth', 'Inception.pth', 'ResNet.pth', 'ViT.pth'];
    const reportMetrics = {
        'DeiT.pth': { mcc: '91.79%', auc: '99.05%' },
        'DenseNet.pth': { mcc: '90.06%', auc: '98.81%' },
        'Inception.pth': { mcc: '90.02%', auc: '99.15%' },
        'ResNet.pth': { mcc: '91.82%', auc: '99.29%' },
        'ViT.pth': { mcc: '90.97%', auc: '98.72%' }
    };

    modelNames.forEach(modelName => {
        const modelData = individualModels[modelName];
        if (modelData) {
            const pred = modelData.predicted_class || '-';
            const probs = modelData.probabilities || {};
            const conf = probs[pred] || 0;
            const confStr = (conf * 100).toFixed(2) + '%';
            const modelMetrics = reportMetrics[modelName] || { mcc: '-', auc: '-' };

            html += `
                <div style="background: #f9f9f9; padding: 10px; margin: 10px 0; border-radius: 5px;">
                    <strong>${modelName.replace('.pth', '')}</strong><br>
                    Predicción: ${pred}<br>
                    Confianza: ${confStr}<br>
                    MCC: ${modelMetrics.mcc}<br>
                    AUC: ${modelMetrics.auc}
                </div>
            `;
        }
    });

    return html;
}

function closeModal() {
    document.getElementById('reportModal').style.display = 'none';
}

// ===== UTILIDADES =====
function showLoading(show) {
    document.getElementById('loading').style.display = show ? 'block' : 'none';
}

function showError(msg) {
    const errorDiv = document.getElementById('error');
    errorDiv.textContent = msg;
    errorDiv.style.display = 'block';
}

function hideError() {
    document.getElementById('error').style.display = 'none';
}

function resetForm() {
    removeImage();
    document.getElementById('resultsContainer').style.display = 'none';
    hideError();
    currentResults = null;
}

// Cerrar modal al hacer click fuera
document.getElementById('reportModal')?.addEventListener('click', function(e) {
    if (e.target === this) {
        closeModal();
    }
});
