const canvas = document.getElementById('imageCanvas');
const ctx = canvas.getContext('2d');
const input = document.getElementById('imageInput');
const uploadBtn = document.getElementById('uploadBtn');
const faceList = document.getElementById('faceList');
const saveBtn = document.getElementById('saveBtn');

// State
let currentImage = null; // Image Object
let isDrawing = false;
let startX, startY;
let currentRect = null;
let rois = []; // List of {x, y, w, h, label}
let currentImageFilename = "";

// Event Listeners
uploadBtn.addEventListener('click', () => {
    const file = input.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('image', file);

    fetch('/upload', {
        method: 'POST',
        body: formData
    })
        .then(res => res.json())
        .then(data => {
            if (data.path) {
                loadImage(data.path);
                currentImageFilename = data.filename;
                rois = []; // Reset ROIs for new image
                updateFaceList();
            }
        })
        .catch(err => console.error(err));
});

function loadImage(src) {
    const img = new Image();
    img.onload = () => {
        currentImage = img;
        resizeCanvas();
        draw();
    };
    img.src = src;
}

function resizeCanvas() {
    if (!currentImage) return;
    // Simple fit logic: Just set canvas to image size.
    // CSS 'overflow: auto' handles scrolling if it's big.
    canvas.width = currentImage.width;
    canvas.height = currentImage.height;
    draw();
}

function draw() {
    if (!currentImage) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(currentImage, 0, 0);

    // Draw existing ROIs
    rois.forEach(roi => {
        ctx.strokeStyle = '#4a90e2';
        ctx.lineWidth = 3;
        ctx.strokeRect(roi.x, roi.y, roi.w, roi.h);

        ctx.fillStyle = '#4a90e2';
        ctx.font = '16px Arial';
        ctx.fillText(roi.label || 'Unknown', roi.x, roi.y - 5);
    });

    // Draw current dragging rect
    if (currentRect) {
        ctx.strokeStyle = '#ff0000'; // Red for active drawing
        ctx.lineWidth = 2;
        ctx.strokeRect(currentRect.x, currentRect.y, currentRect.w, currentRect.h);
    }
}

// Mouse Events for ROI Drawing (Simple 1:1)
canvas.addEventListener('mousedown', (e) => {
    if (!currentImage) return;
    const rect = canvas.getBoundingClientRect();
    startX = e.clientX - rect.left;
    startY = e.clientY - rect.top;
    isDrawing = true;
});

canvas.addEventListener('mousemove', (e) => {
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    const currentX = e.clientX - rect.left;
    const currentY = e.clientY - rect.top;

    currentRect = {
        x: startX,
        y: startY,
        w: currentX - startX,
        h: currentY - startY
    };
    draw();
});

canvas.addEventListener('mouseup', () => {
    if (!isDrawing) return;
    isDrawing = false;

    // Normalize logic
    if (currentRect) {
        let x = currentRect.x;
        let y = currentRect.y;
        let w = currentRect.w;
        let h = currentRect.h;

        if (w < 0) { x += w; w = Math.abs(w); }
        if (h < 0) { y += h; h = Math.abs(h); }

        // Ignore tiny boxes
        if (w > 10 && h > 10) {
            promptForLabel(x, y, w, h);
        }
    }
    currentRect = null;
    draw();
});

// Modal Logic
const modal = document.getElementById('labelModal');
const nameInput = document.getElementById('personNameInput');
const confirmBtn = document.getElementById('confirmLabelBtn');
const cancelBtn = document.getElementById('cancelLabelBtn');
const modalCrop = document.getElementById('modalCrop');

let pendingROI = null;

function promptForLabel(x, y, w, h) {
    pendingROI = { x, y, w, h };
    modal.classList.remove('hidden');
    nameInput.value = '';
    nameInput.focus();

    // Show preview crop
    modalCrop.innerHTML = '';
    const cropCanvas = document.createElement('canvas');
    cropCanvas.width = w;
    cropCanvas.height = h;
    const cropCtx = cropCanvas.getContext('2d');
    cropCtx.drawImage(currentImage, x, y, w, h, 0, 0, w, h);
    modalCrop.appendChild(cropCanvas);

    // Auto-Suggest
    if (currentImageFilename) {
        nameInput.placeholder = "Identifying...";

        fetch('/api/predict_face', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image_filename: currentImageFilename,
                roi: { x, y, w, h }
            })
        })
            .then(res => res.json())
            .then(data => {
                if (data.name) {
                    nameInput.value = data.name;
                    nameInput.placeholder = "Enter Name (e.g. Alice)";
                } else {
                    nameInput.placeholder = "Unknown Face. Enter Name.";
                }
            })
            .catch(err => console.error(err));
    }
}

confirmBtn.addEventListener('click', () => {
    const name = nameInput.value.trim();
    if (name && pendingROI) {
        rois.push({ ...pendingROI, label: name });
        updateFaceList();
        draw();
    }
    closeModal();
});

cancelBtn.addEventListener('click', closeModal);

function closeModal() {
    modal.classList.add('hidden');
    pendingROI = null;
    draw();
}

function updateFaceList() {
    faceList.innerHTML = '';
    rois.forEach((roi, index) => {
        const li = document.createElement('li');

        const span = document.createElement('span');
        span.textContent = `${roi.label} (${Math.round(roi.w)}x${Math.round(roi.h)})`;
        li.appendChild(span);

        // Delete Button (Remove Annotation)
        const delBtn = document.createElement('button');
        delBtn.textContent = 'X';
        delBtn.style.marginLeft = '10px';
        delBtn.style.background = '#e74c3c';
        delBtn.style.padding = '2px 8px';
        delBtn.style.fontSize = '12px';
        delBtn.onclick = () => {
            rois.splice(index, 1);
            draw();
            updateFaceList();
        };
        li.appendChild(delBtn);

        faceList.appendChild(li);
    });
    saveBtn.disabled = rois.length === 0;
}

// Save to Backend
saveBtn.addEventListener('click', () => {
    if (!currentImageFilename || rois.length === 0) return;

    fetch('/api/save_roi', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            image_filename: currentImageFilename,
            rois: rois
        })
    })
        .then(res => res.json())
        .then(data => {
            alert("Annotations saved!");
            // Switch to Next Image flow
            document.getElementById('nextBtn').style.display = 'inline-block';
            document.getElementById('uploadBtn').style.display = 'none';
            saveBtn.disabled = true;
        })
        .catch(err => alert("Error saving"));
});

// Next Button Logic
const nextBtn = document.getElementById('nextBtn');
nextBtn.addEventListener('click', () => {
    // Reset State
    currentImage = null;
    currentImageFilename = "";
    rois = [];
    input.value = '';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    faceList.innerHTML = '';

    // Toggle Buttons
    nextBtn.style.display = 'none';
    document.getElementById('uploadBtn').style.display = 'inline-block';

    // Trigger Upload
    input.click();
});
