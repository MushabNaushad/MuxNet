module pool2x2#(
    parameter int W = 16,
    parameter int H = 24,
    parameter int C = 16
)(
    input logic clk,
    input logic rst,
    input logic [C-1:0] in_data,
    input logic in_valid,
    output logic [C-1:0] data_out,
    output logic out_valid,
    output logic [$clog2(H/2)-1:0] out_y,
    output logic [$clog2(W/2)-1:0] out_x,
    output logic out_last
);
    logic [$clog2(W)-1:0] x;
    logic [$clog2(H)-1:0] y;
    logic [C-1:0] left_px;
    logic [C-1:0] row_buffer [W/2];

    always_ff @(posedge clk or posedge rst ) begin
        if (rst) begin
            x <= 0;
            y <= 0;
            left_px <= 0;
            row_buffer <= '{default: '0};
            out_valid <= 0;
            data_out <= 0;
            out_x <= 0;
            out_y <= 0;
            out_last <= 0;
        end else begin
            out_valid <= 0;
            out_last <= 0;
            if (in_valid) begin
                if (y[0] == 0) begin
                    if (x[0] == 0) begin
                        left_px <= in_data;
                    end else begin
                        row_buffer[ x >> 1] <= (left_px | in_data);
                    end
                end else begin
                    if (x[0] == 0) begin
                        left_px <= in_data;
                    end else begin
                        data_out <= (row_buffer[ x >> 1] | left_px | in_data);
                        out_valid <= 1;
                        out_x <= x >> 1;
                        out_y <= y >> 1;
                        out_last <= (x == W - 1) && (y == H - 1);
                    end
                end

                if (x == W - 1) begin
                    x <= 0;
                    y <= (y == H -1 ? 0 : y + 1);
                end else begin
                    x <= x + 1;
                end
            end
        end
    end

endmodule
