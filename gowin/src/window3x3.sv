module window3x3 #(
    parameter int W = 16,
    parameter int C = 3,
    parameter int H = 24
) (
    input logic clk,
    input logic rst,
    input logic in_valid,
    input logic [C-1:0] in_data,
    output logic [C-1:0] w00, w01, w02,
    output logic [C-1:0] w10, w11, w12,
    output logic [C-1:0] w20, w21, w22,
    output logic out_valid,
    output logic [$clog2(H)-1:0] out_y,
    output logic [$clog2(W)-1:0] out_x,
    output logic out_last
);
    localparam int DEPTH    = 2 * W + 3;
    localparam int LATENCY  = W + 1;
    localparam int TOTAL_PX = H * W;

    logic [C-1:0] shift_reg [DEPTH];
    logic [$clog2(TOTAL_PX):0] px_cnt;
    logic [$clog2(LATENCY+1):0] flush_cnt;
    logic [$clog2(H)-1:0] cy;
    logic [$clog2(W)-1:0] cx;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            shift_reg <= '{default: '0};
            cx <= 0;
            cy <= 0;
            px_cnt <= 0;
            flush_cnt <= 0;
            out_valid <= 0;
            out_x <= 0;
            out_y <= 0;
            out_last <= 0;
        end else begin
            out_valid <= 0;
            out_last <= 0;

            if (in_valid || flush_cnt > 0) begin
                shift_reg[0] <= (flush_cnt > 0) ? '0 : in_data;
                for (int i = 1; i < DEPTH; i++) begin
                    shift_reg[i] <= shift_reg[i-1];
                end
                if (flush_cnt > 0 || px_cnt >= LATENCY) begin
                    out_valid <= 1;
                    out_x <= cx;
                    out_y <= cy;
                    if (cx == W - 1) begin
                        cx <= 0;
                        cy <= (cy == H -1) ? 0 : cy + 1;
                    end else begin
                        cx <= cx + 1;
                    end
                end

                if (flush_cnt > 0) begin
                    flush_cnt <= flush_cnt - 1;
                    if (flush_cnt == 1) begin
                        px_cnt <= 0;
                        cx <= 0;
                        cy <= 0;
                        out_last <= 1;
                    end
                end else begin
                    if (px_cnt == TOTAL_PX - 1) begin
                        flush_cnt <= LATENCY;
                    end
                    px_cnt <= px_cnt + 1;
                end
            end
        end
    end

    logic top_edge, bot_edge, left_edge, right_edge;
    assign top_edge   = (out_y == 0);
    assign bot_edge   = (out_y == H - 1);
    assign left_edge  = (out_x == 0);
    assign right_edge = (out_x == W - 1);

    always_comb begin
        w00 = (top_edge  || left_edge)  ? '0 : shift_reg[2*W + 2];
        w01 = (top_edge)                ? '0 : shift_reg[2*W + 1];
        w02 = (top_edge  || right_edge) ? '0 : shift_reg[2*W];
        w10 = (left_edge)               ? '0 : shift_reg[W + 2];
        w11 =                                  shift_reg[W + 1];
        w12 = (right_edge)              ? '0 : shift_reg[W];
        w20 = (bot_edge  || left_edge)  ? '0 : shift_reg[2];
        w21 = (bot_edge)                ? '0 : shift_reg[1];
        w22 = (bot_edge  || right_edge) ? '0 : shift_reg[0];
    end

endmodule
