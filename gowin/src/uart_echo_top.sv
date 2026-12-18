module uart_echo_top(
    input logic clk,
    input logic uart_rx,
    output logic uart_tx,
    output logic [5:0] led
);
    logic rst = 1;                                
    logic rx_valid, tx_busy;
    logic tx_start = 0;                           
    logic pending = 0;                            
    logic [7:0] data_out;
    logic [7:0] data_in = '0;                      
    localparam int CPB       = 27;               
    localparam int RST_COUNT = 1000;
    logic [9:0] rst_counter = '0;                 
    logic [7:0] buffer = '0;

    uart #(.CLOCKS_PER_BIT(CPB)) dut (
        .rx_in(uart_rx), .clk(clk), .rst(rst),
        .data_in(data_in), .tx_start(tx_start),
        .tx_out(uart_tx), .data_out(data_out),
        .rx_valid(rx_valid), .tx_busy(tx_busy)
    );

    initial led = 6'b111111;                       

    always_ff @(posedge clk) begin
        if(rst_counter >= RST_COUNT) begin
            rst <= 0;
            if(!tx_busy && pending) begin         
                data_in <= buffer;
                tx_start <= 1;
                pending <= 0;
            end else begin
                tx_start <= 0;
            end
            if (rx_valid) begin                   
                buffer <= data_out;                
                led <= ~data_out[5:0];            
                pending <= 1;
            end
        end else begin
            rst <= 1;                              
            rst_counter <= rst_counter + 1;
        end
    end
endmodule