module collect_flat #(
    parameter int C = 32,
    parameter int W = 4,
    parameter int H = 6
)(
    input  logic               clk,
    input  logic               rst,
    input  logic [C-1:0]       data_in,
    input  logic               in_valid,
    output logic               out_valid,
    output logic [(C*H*W)-1:0] data_out
);
    localparam int DEPTH = H * W;

    logic [DEPTH-1:0]          shift_reg [C];
    logic [$clog2(DEPTH)-1:0]  counter;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            shift_reg <= '{default: '0};
            counter   <= '0;
            out_valid <= 1'b0;
        end else begin
            out_valid <= 1'b0;

            if (in_valid) begin
                for (int c = 0; c < C; c++) begin
                    shift_reg[c] <= {data_in[c], shift_reg[c][DEPTH-1:1]};
                end

                if (counter == DEPTH - 1) begin
                    counter   <= '0;
                    out_valid <= 1'b1;
                end else begin
                    counter <= counter + 1'b1;
                end
            end
        end
    end

    for (genvar c = 0; c < C; c++) begin : gen_flat_bus
        assign data_out[c*DEPTH +: DEPTH] = shift_reg[c];
    end

endmodule
