module classify #(
    parameter int CLASS_WIDTH = 50
) (
    input logic clk,
    input logic rst,
    input logic [(CLASS_WIDTH*36)-1:0] data_in,
    input logic in_valid,
    output logic [5:0] data_out,
    output logic [5:0] best, second,
    output logic [5:0] counts [36],
    output logic out_valid
);
    localparam int CLASSES = 36;
    localparam int CNT_W   = $clog2(CLASS_WIDTH + 1);
    localparam logic [5:0] LAST = 6'(CLASSES - 1);

    typedef enum logic [1:0] {
        IDLE = 2'b00,
        SCAN    = 2'b01,
        DONE   = 2'b10
    } state_t;

    state_t current_state;
    logic [(CLASS_WIDTH*36)-1:0] data_reg;
    logic [5:0] counter;
    logic [CNT_W-1:0]       count;
    logic [CLASS_WIDTH-1:0] bits;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            current_state <= IDLE;
            data_reg <= 0;
            out_valid <= 0;
            counts <= '{default: '0};
            best <= 0;
            second <= 0;
            data_out <= 0;
            counter <= 0;
        end else begin
            unique case (current_state)
                IDLE: begin
                    out_valid <= 0;
                    if(in_valid) begin
                        data_reg <= data_in;
                        best <= 0;
                        second <= 0;
                        data_out <= 0;
                        counter <= 0;
                        current_state <= SCAN;
                    end
                end

                SCAN: begin
                    counts[counter] <= count;
                    if (count > best) begin
                        second <= best;
                        best <= count;
                        data_out <= counter;
                    end else if (count > second) begin
                        second <= count;
                    end

                    if (counter == LAST) begin
                        counter <= 0;
                        current_state <= DONE;
                    end else begin
                        counter <= counter + 1;
                    end
                end

                DONE: begin
                    out_valid <= 1;
                    current_state <= IDLE;
                    counter <= 0;
                end

                default: current_state <= IDLE;
            endcase
        end
    end

    assign bits = data_reg[counter*CLASS_WIDTH +: CLASS_WIDTH];

    always_comb begin
        count = '0;
        for (int i = 0; i < CLASS_WIDTH; i++) begin
            count = count + CNT_W'(bits[i]);
        end
    end

endmodule
