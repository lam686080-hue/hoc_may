const aiData = document.getElementById("ai-data");

async function updateData() {
    const status = document.getElementById("data-status");

    try {
        const response = await fetch("/data", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error("HTTP error");
        }

        const data = await response.json();

        if (Object.keys(data).length === 0) {
            status.textContent = "WAITING";
            status.className = "status-waiting";

            aiData.textContent =
                "Đang chờ dữ liệu từ AI...";

            document.getElementById("face-name").textContent = "--";
            document.getElementById("face-message").textContent =
                "Chưa có dữ liệu nhận diện";

            document.getElementById("confidence").textContent = "--";
            document.getElementById("face-count").textContent = "0";

            return;
        }

        aiData.textContent = JSON.stringify(data, null, 2);

        document.getElementById("update-time").textContent =
            data.time || "--:--:--";

        const name = data.name || data.person || "--";

        document.getElementById("face-name").textContent = name;

        document.getElementById("face-message").textContent =
            name !== "--"
                ? "Đã nhận được kết quả nhận diện"
                : "Đã nhận dữ liệu JSON";

        const confidence =
            data.confidence ?? data.confidence_score;

        let confidenceText = "--";

        if (confidence !== undefined && confidence !== null) {
            if (typeof confidence === "number") {
                confidenceText =
                    (confidence <= 1
                        ? confidence * 100
                        : confidence
                    ).toFixed(1) + "%";
            } else {
                confidenceText = confidence;
            }
        }

        document.getElementById("confidence").textContent =
            confidenceText;

        document.getElementById("face-count").textContent =
            data.count ?? data.face_count ?? 0;

        status.textContent = "CONNECTED";
        status.className = "";

    } catch (error) {
        status.textContent = "DISCONNECTED";
        status.className = "status-disconnected";
        console.error("Loi nhan du lieu:", error);
    }
}

updateData();
setInterval(updateData, 1000);


// Trang thai camera
const camera = document.getElementById("camera");
const message = document.getElementById("camera-message");

camera.onload = function() {
    message.style.display = "none";
};

camera.onerror = function() {
    message.style.display = "block";
    message.textContent = "ĐANG CHỜ CAMERA...";
};


// Lịch sử điểm danh
const historyRows = document.getElementById("history-rows");
const historySummary = document.getElementById("history-summary");
const historyTableWrap = document.querySelector(".history-table-wrap");
let historySnapshot = null;
let historyLoaded = false;
let historyErrorShown = false;

function themThongBaoLichSu(text) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");

    cell.colSpan = 3;
    cell.textContent = text;
    row.appendChild(cell);
    historyRows.replaceChildren(row);
}

async function loadHistory() {
    try {
        const response = await fetch("/history", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }

        const history = await response.json();
        const records = history.records;

        if (!Array.isArray(records)) {
            throw new Error("Dữ liệu lịch sử không hợp lệ");
        }

        const total = Number(history.total) || records.length;
        const snapshot = JSON.stringify({ total, records });

        if (snapshot !== historySnapshot) {
            const rows = document.createDocumentFragment();

            if (records.length === 0) {
                const row = document.createElement("tr");
                const cell = document.createElement("td");

                cell.colSpan = 3;
                cell.textContent = "Chưa có dữ liệu lịch sử.";
                row.appendChild(cell);
                rows.appendChild(row);
            }

            for (const record of records) {
                const row = document.createElement("tr");
                const timeCell = document.createElement("td");
                const nameCell = document.createElement("td");
                const confidenceCell = document.createElement("td");
                const confidence = Number(record.xac_suat);

                timeCell.textContent = record.thoi_gian || "--";
                nameCell.textContent = record.ten || "--";
                confidenceCell.textContent =
                    record.xac_suat !== undefined &&
                    record.xac_suat !== "" &&
                    Number.isFinite(confidence)
                        ? `${(confidence <= 1 ? confidence * 100 : confidence)
                            .toLocaleString("vi-VN", {
                                minimumFractionDigits: 1,
                                maximumFractionDigits: 1
                            })}%`
                        : "--";

                row.append(timeCell, nameCell, confidenceCell);
                rows.appendChild(row);
            }

            const scrollTop = historyTableWrap.scrollTop;
            const scrollLeft = historyTableWrap.scrollLeft;
            historyRows.replaceChildren(rows);
            historyTableWrap.scrollTop = scrollTop;
            historyTableWrap.scrollLeft = scrollLeft;
            historySnapshot = snapshot;
        }

        historyLoaded = true;
        historyErrorShown = false;
        const summary =
            records.length === 0
                ? "Chưa có bản ghi điểm danh."
                : `Hiển thị ${records.length} bản ghi gần nhất trong tổng số ${total}.`;
        if (historySummary.textContent !== summary) {
            historySummary.textContent = summary;
        }
    } catch (error) {
        const summary = historyLoaded
            ? "Không cập nhật được lịch sử; đang giữ dữ liệu đã tải."
            : "Không tải được lịch sử.";
        if (historySummary.textContent !== summary) {
            historySummary.textContent = summary;
        }

        if (!historyLoaded && !historyErrorShown) {
            themThongBaoLichSu("Lỗi tải lịch sử. Vui lòng thử lại.");
            historyErrorShown = true;
        }

        console.error("Lỗi tải lịch sử điểm danh:", error);
    }
}

loadHistory();
setInterval(loadHistory, 10000);